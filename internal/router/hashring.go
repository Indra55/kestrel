package router

import (
	"fmt"
	"math"
	"sort"
	"sync"

	"github.com/cespare/xxhash/v2"
)

// RingNode describes a backend's placement weight on the consistent hash ring.
type RingNode struct {
	ID     string
	Weight int
}

// NodeState captures live eligibility and load for bounded-load selection.
type NodeState struct {
	Healthy     bool
	Load        int64
	MaxInFlight int64
}

type vnode struct {
	hash uint64
	id   string
}

// HashRing implements Consistent Hashing with Bounded Loads
// (Mirrokni, Thorup & Zadimoghaddam).
type HashRing struct {
	mu         sync.RWMutex
	replicas   int
	loadFactor float64
	ring       []vnode
	nodes      map[string]int // id -> weight
}

// NewHashRing creates a consistent hash ring with replicas virtual nodes per
// unit weight and bounded load factor c >= 1.0.
func NewHashRing(replicas int, loadFactor float64, nodes []RingNode) *HashRing {
	if replicas <= 0 {
		replicas = 150
	}
	if loadFactor < 1.0 {
		loadFactor = 1.25
	}
	hr := &HashRing{
		replicas:   replicas,
		loadFactor: loadFactor,
		nodes:      make(map[string]int, len(nodes)),
	}
	for _, n := range nodes {
		if n.ID == "" {
			continue
		}
		w := n.Weight
		if w <= 0 {
			w = 1
		}
		hr.nodes[n.ID] = w
	}
	hr.rebuildLocked()
	return hr
}

// Add inserts or updates a node on the ring.
func (hr *HashRing) Add(node RingNode) {
	if node.ID == "" {
		return
	}
	w := node.Weight
	if w <= 0 {
		w = 1
	}
	hr.mu.Lock()
	hr.nodes[node.ID] = w
	hr.rebuildLocked()
	hr.mu.Unlock()
}

// Remove deletes a node from the ring.
func (hr *HashRing) Remove(id string) {
	hr.mu.Lock()
	if _, ok := hr.nodes[id]; ok {
		delete(hr.nodes, id)
		hr.rebuildLocked()
	}
	hr.mu.Unlock()
}

func (hr *HashRing) rebuildLocked() {
	totalVNodes := 0
	for _, w := range hr.nodes {
		totalVNodes += w * hr.replicas
	}
	ring := make([]vnode, 0, totalVNodes)
	for id, w := range hr.nodes {
		count := w * hr.replicas
		for i := 0; i < count; i++ {
			h := xxhash.Sum64String(fmt.Sprintf("%s#%d", id, i))
			ring = append(ring, vnode{hash: h, id: id})
		}
	}
	sort.Slice(ring, func(i, j int) bool {
		if ring[i].hash == ring[j].hash {
			return ring[i].id < ring[j].id
		}
		return ring[i].hash < ring[j].hash
	})
	hr.ring = ring
}

// Pick selects a healthy backend for key respecting both the Mirrokni et al.
// bounded-load cap ceil(loadFactor * (totalLoad + 1) / healthyCount) and each
// node's hard MaxInFlight limit.
//
// Returns ("", ErrNoHealthyBackend) if no node is healthy, or
// ("", ErrAllBackendsSaturated) if healthy nodes exist but all are at MaxInFlight.
func (hr *HashRing) Pick(key []byte, stateFn func(id string) NodeState) (string, error) {
	hr.mu.RLock()
	defer hr.mu.RUnlock()

	if len(hr.ring) == 0 || len(hr.nodes) == 0 {
		return "", ErrNoHealthyBackend
	}

	// Snapshot live node states once to compute consistent bounded-load ceiling.
	states := make(map[string]NodeState, len(hr.nodes))
	var healthyCount int
	var unsaturatedCount int
	var totalLoad int64

	for id := range hr.nodes {
		st := stateFn(id)
		states[id] = st
		if st.Healthy {
			healthyCount++
			totalLoad += st.Load
			if st.MaxInFlight <= 0 || st.Load < st.MaxInFlight {
				unsaturatedCount++
			}
		}
	}

	if healthyCount == 0 {
		return "", ErrNoHealthyBackend
	}
	if unsaturatedCount == 0 {
		return "", ErrAllBackendsSaturated
	}

	avg := float64(totalLoad+1) / float64(healthyCount)
	bound := int64(math.Ceil(hr.loadFactor * avg))
	if bound < 1 {
		bound = 1
	}

	keyHash := xxhash.Sum64(key)
	start := sort.Search(len(hr.ring), func(i int) bool {
		return hr.ring[i].hash >= keyHash
	})
	if start == len(hr.ring) {
		start = 0
	}

	visited := make(map[string]struct{}, len(hr.nodes))
	fallbackID := ""
	var fallbackLoad int64 = math.MaxInt64

	n := len(hr.ring)
	for step := 0; step < n && len(visited) < len(hr.nodes); step++ {
		id := hr.ring[(start+step)%n].id
		if _, seen := visited[id]; seen {
			continue
		}
		visited[id] = struct{}{}

		st := states[id]
		if !st.Healthy {
			continue
		}
		if st.MaxInFlight > 0 && st.Load >= st.MaxInFlight {
			continue
		}
		// Primary bounded-load match.
		if st.Load < bound {
			return id, nil
		}
		// Track least-loaded unsaturated node as fallback (can happen when
		// heterogeneous MaxInFlight caps push load onto a subset of nodes).
		if st.Load < fallbackLoad {
			fallbackLoad = st.Load
			fallbackID = id
		}
	}

	if fallbackID != "" {
		return fallbackID, nil
	}
	return "", ErrAllBackendsSaturated
}
