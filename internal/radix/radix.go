package radix

import (
	"sync"
	"sync/atomic"
	"time"

	"github.com/cespare/xxhash/v2"
)

const (
	defaultBlockSize     = 64
	defaultMaxNodes      = 100_000
	defaultTTL           = 5 * time.Minute
	defaultEvictInterval = 30 * time.Second

	// stackHashCap avoids heap allocation on Insert for prompts up to
	// stackHashCap * blockSize bytes (4 KiB at default 64-byte blocks).
	stackHashCap = 64
)

// Config configures a prefix-index Radix Tree.
type Config struct {
	// BlockSize is the byte size of each hashed prefix chunk. Defaults to 64.
	BlockSize int
	// MaxNodes caps the number of non-root nodes before LRU leaf eviction kicks in.
	// Defaults to 100,000.
	MaxNodes int
	// TTL expires backend prefix entries that have not been refreshed within TTL.
	// Zero disables TTL expiration.
	TTL time.Duration
	// EvictInterval controls how often the background janitor sweeps expired entries.
	// Zero disables the background janitor (expired entries are still ignored on read
	// and can be swept manually via EvictExpired).
	EvictInterval time.Duration
	// NowFunc optionally overrides time.Now for deterministic testing.
	NowFunc func() time.Time
}

// Stats captures a snapshot of tree size and eviction counters.
type Stats struct {
	NodeCount      int
	LeafCount      int
	Evictions      uint64
	TTLExpirations uint64
}

type backendEntry struct {
	id         string
	lastAccess int64 // UnixNano
}

type node struct {
	edge     []uint64
	backends []backendEntry
	children map[uint64]*node
	parent   *node

	// Intrusive doubly-linked list pointers for the leaf LRU list.
	// Only leaf nodes (len(children) == 0, node != root) reside in leafLRU.
	lruPrev  *node
	lruNext  *node
	inLRU    bool
	lruStamp int64 // lastAccess value recorded when placed/moved in leafLRU

	// Updated atomically on reads (under RLock) for lock-free second-chance LRU.
	lastAccess atomic.Int64
}

func (n *node) upsertBackend(backendID string, nowNano int64) {
	for i := range n.backends {
		if n.backends[i].id == backendID {
			if nowNano > n.backends[i].lastAccess {
				n.backends[i].lastAccess = nowNano
			}
			return
		}
	}
	n.backends = append(n.backends, backendEntry{
		id:         backendID,
		lastAccess: nowNano,
	})
}

func (n *node) removeBackend(backendID string) bool {
	for i := range n.backends {
		if n.backends[i].id == backendID {
			last := len(n.backends) - 1
			n.backends[i] = n.backends[last]
			n.backends[last] = backendEntry{}
			n.backends = n.backends[:last]
			return true
		}
	}
	return false
}

func (n *node) bestBackend(cutoffNano int64, allow func(string) bool) (string, bool) {
	var bestID string
	var bestTS int64
	found := false
	for i := range n.backends {
		b := n.backends[i]
		if cutoffNano > 0 && b.lastAccess < cutoffNano {
			continue
		}
		if allow != nil && !allow(b.id) {
			continue
		}
		if !found || b.lastAccess > bestTS {
			bestID = b.id
			bestTS = b.lastAccess
			found = true
		}
	}
	return bestID, found
}

func cloneBackends(src []backendEntry) []backendEntry {
	if len(src) == 0 {
		return nil
	}
	dst := make([]backendEntry, len(src))
	copy(dst, src)
	return dst
}

// Tree is a thread-safe, LRU- and TTL-evicting compressed Radix Tree keyed by
// fixed-size xxhash64 block digests.
type Tree struct {
	mu        sync.RWMutex
	root      *node
	blockSize int
	maxNodes  int
	ttl       time.Duration
	now       func() time.Time

	nodeCount int
	lruHead   *node // MRU leaf
	lruTail   *node // LRU leaf
	lruLen    int

	evictions      atomic.Uint64
	ttlExpirations atomic.Uint64

	hashPool sync.Pool

	stopCh    chan struct{}
	closeOnce sync.Once
	wg        sync.WaitGroup
}

// New constructs a new Radix Tree and starts its background TTL eviction
// janitor if both TTL and EvictInterval are positive.
func New(cfg Config) *Tree {
	if cfg.BlockSize <= 0 {
		cfg.BlockSize = defaultBlockSize
	}
	if cfg.MaxNodes <= 0 {
		cfg.MaxNodes = defaultMaxNodes
	}
	if cfg.NowFunc == nil {
		cfg.NowFunc = time.Now
	}

	t := &Tree{
		root:      &node{},
		blockSize: cfg.BlockSize,
		maxNodes:  cfg.MaxNodes,
		ttl:       cfg.TTL,
		now:       cfg.NowFunc,
		stopCh:    make(chan struct{}),
	}
	t.hashPool.New = func() any {
		buf := make([]uint64, 0, 256)
		return &buf
	}

	if cfg.TTL > 0 && cfg.EvictInterval > 0 {
		t.wg.Add(1)
		go t.janitor(cfg.EvictInterval)
	}
	return t
}

// Close stops the background eviction goroutine and waits for it to exit.
func (t *Tree) Close() {
	t.closeOnce.Do(func() {
		close(t.stopCh)
	})
	t.wg.Wait()
}

func (t *Tree) janitor(interval time.Duration) {
	defer t.wg.Done()
	ticker := time.NewTicker(interval)
	defer ticker.Stop()

	for {
		select {
		case <-t.stopCh:
			return
		case <-ticker.C:
			t.EvictExpired()
		}
	}
}

// BlockSize returns the configured block size in bytes.
func (t *Tree) BlockSize() int {
	return t.blockSize
}

// Stats returns a point-in-time snapshot of tree size and eviction statistics.
func (t *Tree) Stats() Stats {
	t.mu.RLock()
	nodeCount := t.nodeCount
	leafCount := t.lruLen
	t.mu.RUnlock()

	return Stats{
		NodeCount:      nodeCount,
		LeafCount:      leafCount,
		Evictions:      t.evictions.Load(),
		TTLExpirations: t.ttlExpirations.Load(),
	}
}

// LongestPrefixMatch returns the most recently accessed non-expired backend
// holding the longest block-aligned prefix of prompt, along with the matched
// length in bytes.
//
// This method takes only a shared RLock and performs zero heap allocations on
// the hot path by hashing blocks lazily as it descends the tree.
func (t *Tree) LongestPrefixMatch(prompt []byte) (backendID string, matchLen int) {
	return t.LongestPrefixMatchFilter(prompt, nil)
}

// LongestPrefixMatchFilter behaves like LongestPrefixMatch, restricting
// candidate backends to those for which allow(backendID) returns true.
func (t *Tree) LongestPrefixMatchFilter(prompt []byte, allow func(backendID string) bool) (backendID string, matchLen int) {
	blockSize := t.blockSize
	if len(prompt) < blockSize {
		return "", 0
	}

	nowNano := t.now().UnixNano()
	var cutoff int64
	if t.ttl > 0 {
		cutoff = nowNano - int64(t.ttl)
	}

	t.mu.RLock()
	curr := t.root
	offset := 0
	var bestNode *node

	for offset+blockSize <= len(prompt) {
		if curr.children == nil {
			break
		}
		h := xxhash.Sum64(prompt[offset : offset+blockSize])
		child := curr.children[h]
		if child == nil {
			break
		}

		edge := child.edge
		matched := 1 // edge[0] matched h
		offset += blockSize

		for matched < len(edge) && offset+blockSize <= len(prompt) {
			if xxhash.Sum64(prompt[offset:offset+blockSize]) != edge[matched] {
				break
			}
			matched++
			offset += blockSize
		}

		if id, ok := child.bestBackend(cutoff, allow); ok {
			backendID = id
			matchLen = offset
			bestNode = child
		} else {
			// Because Insert updates every ancestor along the path with the
			// same or newer timestamp, no descendant can hold an eligible
			// non-expired backend if child does not.
			break
		}

		if matched < len(edge) {
			break
		}
		curr = child
	}

	if bestNode != nil && nowNano > bestNode.lastAccess.Load() {
		bestNode.lastAccess.Store(nowNano)
	}
	t.mu.RUnlock()

	return backendID, matchLen
}

// Insert indexes all full blockSize-byte blocks of prompt as cached on
// backendID, updating lastAccessTime along the full path and enforcing MaxNodes
// via second-chance LRU leaf eviction.
func (t *Tree) Insert(prompt []byte, backendID string) {
	if backendID == "" {
		return
	}
	blockSize := t.blockSize
	numBlocks := len(prompt) / blockSize
	if numBlocks == 0 {
		return
	}

	var stackBuf [stackHashCap]uint64
	var hashes []uint64
	var pooled *[]uint64
	if numBlocks <= stackHashCap {
		hashes = stackBuf[:numBlocks]
	} else {
		pooled = t.hashPool.Get().(*[]uint64)
		buf := *pooled
		if cap(buf) < numBlocks {
			buf = make([]uint64, numBlocks)
		} else {
			buf = buf[:numBlocks]
		}
		hashes = buf
		defer func() {
			*pooled = buf[:0]
			t.hashPool.Put(pooled)
		}()
	}

	for i := 0; i < numBlocks; i++ {
		off := i * blockSize
		hashes[i] = xxhash.Sum64(prompt[off : off+blockSize])
	}

	nowNano := t.now().UnixNano()

	t.mu.Lock()
	defer t.mu.Unlock()

	curr := t.root
	idx := 0
	var touchedLeaf *node

	for idx < numBlocks {
		h := hashes[idx]
		child := curr.children[h]
		if child == nil {
			// Attach a new compressed leaf for the remaining blocks.
			if curr != t.root && curr.inLRU {
				t.lruRemoveLocked(curr)
			}
			if curr.children == nil {
				curr.children = make(map[uint64]*node, 1)
			}
			rem := make([]uint64, numBlocks-idx)
			copy(rem, hashes[idx:])
			leaf := &node{
				edge:     rem,
				backends: []backendEntry{{id: backendID, lastAccess: nowNano}},
				parent:   curr,
				lruStamp: nowNano,
			}
			leaf.lastAccess.Store(nowNano)
			curr.children[h] = leaf
			t.nodeCount++
			t.lruPushFrontLocked(leaf)
			touchedLeaf = leaf
			break
		}

		// Compare input blocks against child.edge.
		edge := child.edge
		k := 1 // edge[0] == hashes[idx]
		for k < len(edge) && idx+k < numBlocks && edge[k] == hashes[idx+k] {
			k++
		}

		if k == len(edge) {
			// Full match along child.edge.
			child.upsertBackend(backendID, nowNano)
			if nowNano > child.lastAccess.Load() {
				child.lastAccess.Store(nowNano)
			}
			idx += k
			if idx == numBlocks {
				if child.inLRU {
					child.lruStamp = nowNano
					t.lruMoveToFrontLocked(child)
					touchedLeaf = child
				}
				break
			}
			curr = child
			continue
		}

		// Partial match (0 < k < len(edge)): split child into mid -> {child, newLeaf?}.
		midEdge := make([]uint64, k)
		copy(midEdge, edge[:k])

		mid := &node{
			edge:     midEdge,
			backends: cloneBackends(child.backends),
			children: make(map[uint64]*node, 2),
			parent:   curr,
			lruStamp: nowNano,
		}
		mid.upsertBackend(backendID, nowNano)
		mid.lastAccess.Store(nowNano)

		// Shorten existing child's edge to its suffix.
		childSuffix := make([]uint64, len(edge)-k)
		copy(childSuffix, edge[k:])
		child.edge = childSuffix
		child.parent = mid

		mid.children[childSuffix[0]] = child
		curr.children[midEdge[0]] = mid
		t.nodeCount++

		idx += k
		if idx < numBlocks {
			rem := make([]uint64, numBlocks-idx)
			copy(rem, hashes[idx:])
			leaf := &node{
				edge:     rem,
				backends: []backendEntry{{id: backendID, lastAccess: nowNano}},
				parent:   mid,
				lruStamp: nowNano,
			}
			leaf.lastAccess.Store(nowNano)
			mid.children[rem[0]] = leaf
			t.nodeCount++
			t.lruPushFrontLocked(leaf)
			touchedLeaf = leaf
		}
		break
	}

	if t.nodeCount > t.maxNodes {
		t.enforceMaxNodesLocked(touchedLeaf)
	}
}

// RemoveBackend removes all prefix associations for backendID and prunes or
// re-compresses any resulting empty nodes.
func (t *Tree) RemoveBackend(backendID string) int {
	if backendID == "" {
		return 0
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.pruneSubtreeLocked(t.root, 0, backendID)
}

// EvictExpired sweeps backend entries older than TTL and prunes or compresses
// any nodes that become empty. Returns the number of nodes removed.
func (t *Tree) EvictExpired() int {
	if t.ttl <= 0 {
		return 0
	}
	cutoff := t.now().UnixNano() - int64(t.ttl)

	t.mu.Lock()
	defer t.mu.Unlock()

	removed := t.pruneSubtreeLocked(t.root, cutoff, "")
	if removed > 0 {
		t.ttlExpirations.Add(uint64(removed))
	}
	return removed
}

func (t *Tree) pruneSubtreeLocked(n *node, cutoffNano int64, removeBackendID string) int {
	removed := 0
	for _, child := range n.children {
		removed += t.pruneSubtreeLocked(child, cutoffNano, removeBackendID)
	}

	if n == t.root {
		return removed
	}

	if removeBackendID != "" {
		n.removeBackend(removeBackendID)
	}
	if cutoffNano > 0 && len(n.backends) > 0 {
		kept := n.backends[:0]
		for _, b := range n.backends {
			if b.lastAccess >= cutoffNano {
				kept = append(kept, b)
			}
		}
		for i := len(kept); i < len(n.backends); i++ {
			n.backends[i] = backendEntry{}
		}
		n.backends = kept
	}

	if len(n.children) == 0 {
		n.children = nil
		if len(n.backends) == 0 {
			if n.inLRU {
				t.lruRemoveLocked(n)
			}
			delete(n.parent.children, n.edge[0])
			n.parent = nil
			t.nodeCount--
			return removed + 1
		}
		if !n.inLRU {
			n.lruStamp = n.lastAccess.Load()
			t.lruPushFrontLocked(n)
		}
		return removed
	}

	if len(n.children) == 1 {
		if t.tryCompressLocked(n) {
			return removed + 1
		}
	}
	return removed
}

func (t *Tree) enforceMaxNodesLocked(protected *node) {
	promotions := 0
	for t.nodeCount > t.maxNodes && t.lruLen > 0 {
		victim := t.lruTail
		if victim == protected && t.lruLen > 1 {
			victim = victim.lruPrev
		}

		// Second-chance LRU: if readers touched this leaf since it was placed
		// in the LRU list, promote it once instead of evicting immediately.
		if victim != protected && promotions < t.lruLen {
			if readTS := victim.lastAccess.Load(); readTS > victim.lruStamp {
				victim.lruStamp = readTS
				t.lruMoveToFrontLocked(victim)
				promotions++
				continue
			}
		}

		t.evictLeafLocked(victim)
		t.evictions.Add(1)
		promotions = 0
	}
}

func (t *Tree) evictLeafLocked(leaf *node) {
	t.lruRemoveLocked(leaf)
	parent := leaf.parent
	delete(parent.children, leaf.edge[0])
	leaf.parent = nil
	t.nodeCount--

	// Walk up while ancestors become empty leaves or compressible single-child chains.
	for parent != nil && parent != t.root {
		if len(parent.children) == 0 {
			parent.children = nil
			if len(parent.backends) == 0 {
				gp := parent.parent
				delete(gp.children, parent.edge[0])
				parent.parent = nil
				t.nodeCount--
				parent = gp
				continue
			}
			if !parent.inLRU {
				parent.lruStamp = parent.lastAccess.Load()
				t.lruPushFrontLocked(parent)
			}
			return
		}
		if len(parent.children) == 1 {
			gp := parent.parent
			if t.tryCompressLocked(parent) {
				parent = gp
				continue
			}
		}
		return
	}
}

// tryCompressLocked merges a single-child internal node n into its sole child
// when n carries no backend association that isn't already represented on that
// child. This preserves exact prefix-backend mapping accuracy while preventing
// degenerate chains after evictions.
func (t *Tree) tryCompressLocked(n *node) bool {
	if n == t.root || len(n.children) != 1 {
		return false
	}
	var onlyChild *node
	for _, c := range n.children {
		onlyChild = c
	}

	if !backendsSubsetOf(n.backends, onlyChild.backends) {
		return false
	}

	merged := make([]uint64, len(n.edge)+len(onlyChild.edge))
	copy(merged, n.edge)
	copy(merged[len(n.edge):], onlyChild.edge)

	onlyChild.edge = merged
	onlyChild.parent = n.parent
	n.parent.children[merged[0]] = onlyChild

	n.parent = nil
	n.children = nil
	t.nodeCount--
	return true
}

func backendsSubsetOf(sub, super []backendEntry) bool {
	if len(sub) == 0 {
		return true
	}
	if len(sub) > len(super) {
		return false
	}
	for _, sb := range sub {
		matched := false
		for _, pb := range super {
			if pb.id == sb.id && pb.lastAccess >= sb.lastAccess {
				matched = true
				break
			}
		}
		if !matched {
			return false
		}
	}
	return true
}

func (t *Tree) lruPushFrontLocked(n *node) {
	if n.inLRU {
		t.lruMoveToFrontLocked(n)
		return
	}
	n.lruPrev = nil
	n.lruNext = t.lruHead
	if t.lruHead != nil {
		t.lruHead.lruPrev = n
	} else {
		t.lruTail = n
	}
	t.lruHead = n
	n.inLRU = true
	t.lruLen++
}

func (t *Tree) lruRemoveLocked(n *node) {
	if !n.inLRU {
		return
	}
	if n.lruPrev != nil {
		n.lruPrev.lruNext = n.lruNext
	} else {
		t.lruHead = n.lruNext
	}
	if n.lruNext != nil {
		n.lruNext.lruPrev = n.lruPrev
	} else {
		t.lruTail = n.lruPrev
	}
	n.lruPrev = nil
	n.lruNext = nil
	n.inLRU = false
	t.lruLen--
}

func (t *Tree) lruMoveToFrontLocked(n *node) {
	if !n.inLRU || t.lruHead == n {
		return
	}
	t.lruRemoveLocked(n)
	t.lruPushFrontLocked(n)
}
