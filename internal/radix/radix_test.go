package radix

import (
	"bytes"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

type fakeClock struct {
	mu  sync.Mutex
	now time.Time
}

func newFakeClock(start time.Time) *fakeClock {
	return &fakeClock{now: start}
}

func (c *fakeClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.now
}

func (c *fakeClock) Advance(d time.Duration) {
	c.mu.Lock()
	c.now = c.now.Add(d)
	c.mu.Unlock()
}

func makePrompt(blocks ...string) []byte {
	var buf bytes.Buffer
	for _, b := range blocks {
		buf.WriteString(b)
	}
	return buf.Bytes()
}

func TestInsertAndLongestPrefixMatch(t *testing.T) {
	clk := newFakeClock(time.Unix(1_700_000_000, 0))
	tree := New(Config{
		BlockSize: 8,
		MaxNodes:  100,
		TTL:       time.Minute,
		NowFunc:   clk.Now,
	})
	defer tree.Close()

	// Prompt shorter than one block should not match or insert.
	tree.Insert([]byte("short"), "b1")
	if id, n := tree.LongestPrefixMatch([]byte("short")); id != "" || n != 0 {
		t.Fatalf("short prompt got (%q, %d), want (\"\", 0)", id, n)
	}

	sys := "SYSTEM01SYSTEM02" // 16 bytes = 2 blocks
	p1 := makePrompt(sys, "USER0001", "TURN0001")
	p2 := makePrompt(sys, "USER0002", "TURN0002")

	tree.Insert(p1, "vllm-1")
	clk.Advance(time.Second)

	// Exact match
	if id, n := tree.LongestPrefixMatch(p1); id != "vllm-1" || n != 32 {
		t.Fatalf("exact match p1 got (%q, %d), want (vllm-1, 32)", id, n)
	}

	// Partial match along compressed edge before any split occurs!
	queryPartial := makePrompt(sys, "DIFF0001", "XXXX0001")
	if id, n := tree.LongestPrefixMatch(queryPartial); id != "vllm-1" || n != 16 {
		t.Fatalf("partial match before split got (%q, %d), want (vllm-1, 16)", id, n)
	}

	// Insert p2 on vllm-2 (forces edge split at 16 bytes).
	tree.Insert(p2, "vllm-2")
	clk.Advance(time.Second)

	// Full match for p1 still pins to vllm-1 (32 bytes).
	if id, n := tree.LongestPrefixMatch(p1); id != "vllm-1" || n != 32 {
		t.Fatalf("post-split p1 got (%q, %d), want (vllm-1, 32)", id, n)
	}
	// Full match for p2 pins to vllm-2 (32 bytes).
	if id, n := tree.LongestPrefixMatch(p2); id != "vllm-2" || n != 32 {
		t.Fatalf("post-split p2 got (%q, %d), want (vllm-2, 32)", id, n)
	}
	// Shared prefix query should pick most recently accessed backend (vllm-2) at 16 bytes.
	if id, n := tree.LongestPrefixMatch(queryPartial); id != "vllm-2" || n != 16 {
		t.Fatalf("shared prefix got (%q, %d), want (vllm-2, 16)", id, n)
	}

	// Filtered match excluding vllm-2 should cleanly fall back to vllm-1 at 16 bytes.
	if id, n := tree.LongestPrefixMatchFilter(queryPartial, func(b string) bool { return b != "vllm-2" }); id != "vllm-1" || n != 16 {
		t.Fatalf("filtered match got (%q, %d), want (vllm-1, 16)", id, n)
	}

	// Filtered match for p1 excluding vllm-1 should fall back to shared ancestor (vllm-2, 16 bytes).
	if id, n := tree.LongestPrefixMatchFilter(p1, func(b string) bool { return b != "vllm-1" }); id != "vllm-2" || n != 16 {
		t.Fatalf("ancestor fallback match got (%q, %d), want (vllm-2, 16)", id, n)
	}

	// Inserting a shorter prefix of an existing edge splits cleanly.
	tree.Insert([]byte("SYSTEM01"), "vllm-3")
	if id, n := tree.LongestPrefixMatch([]byte("SYSTEM01ZZZZZZZZ")); id != "vllm-3" || n != 8 {
		t.Fatalf("shorter prefix split got (%q, %d), want (vllm-3, 8)", id, n)
	}
	if id, n := tree.LongestPrefixMatch(p1); id != "vllm-1" || n != 32 {
		t.Fatalf("p1 after shorter split got (%q, %d), want (vllm-1, 32)", id, n)
	}
}

func TestLRUEvictionAndSecondChance(t *testing.T) {
	clk := newFakeClock(time.Unix(1_700_000_000, 0))
	tree := New(Config{
		BlockSize: 8,
		MaxNodes:  3,
		TTL:       time.Hour,
		NowFunc:   clk.Now,
	})
	defer tree.Close()

	pA := []byte("AAAAAAAA11111111")
	pB := []byte("BBBBBBBB22222222")
	pC := []byte("CCCCCCCC33333333")
	pD := []byte("DDDDDDDD44444444")

	tree.Insert(pA, "b1")
	clk.Advance(time.Second)
	tree.Insert(pB, "b2")
	clk.Advance(time.Second)
	tree.Insert(pC, "b3")
	clk.Advance(time.Second)

	// Read pA so it gets a second chance under LRU eviction!
	if id, n := tree.LongestPrefixMatch(pA); id != "b1" || n != 16 {
		t.Fatalf("read pA got (%q, %d), want (b1, 16)", id, n)
	}
	clk.Advance(time.Second)

	// Inserting pD exceeds MaxNodes=3; pA was read recently, so pB must be evicted.
	tree.Insert(pD, "b4")

	st := tree.Stats()
	if st.NodeCount > 3 {
		t.Fatalf("NodeCount = %d, want <= 3", st.NodeCount)
	}
	if st.Evictions == 0 {
		t.Fatal("expected at least 1 LRU eviction")
	}

	if id, _ := tree.LongestPrefixMatch(pB); id != "" {
		t.Fatalf("expected pB to be evicted, got %q", id)
	}
	if id, n := tree.LongestPrefixMatch(pA); id != "b1" || n != 16 {
		t.Fatalf("expected pA to survive via second-chance LRU, got (%q, %d)", id, n)
	}
	if id, n := tree.LongestPrefixMatch(pD); id != "b4" || n != 16 {
		t.Fatalf("expected pD to exist, got (%q, %d)", id, n)
	}
}

func TestTTLExpirationAndBackgroundJanitor(t *testing.T) {
	clk := newFakeClock(time.Unix(1_700_000_000, 0))
	tree := New(Config{
		BlockSize: 8,
		MaxNodes:  100,
		TTL:       10 * time.Second,
		NowFunc:   clk.Now,
	})
	defer tree.Close()

	sys := "SYS_BLK1SYS_BLK2"
	p1 := makePrompt(sys, "USER_AA1")
	p2 := makePrompt(sys, "USER_BB2")

	tree.Insert(p1, "b1")
	clk.Advance(6 * time.Second)
	tree.Insert(p2, "b2")

	// Advance 5 more seconds: p1 (age 11s) is expired, p2 (age 5s) is fresh.
	clk.Advance(5 * time.Second)

	// Immediate read-path enforcement: p1 leaf expired, falls back to shared ancestor b2 (16B).
	if id, n := tree.LongestPrefixMatch(p1); id != "b2" || n != 16 {
		t.Fatalf("expired p1 read got (%q, %d), want (b2, 16)", id, n)
	}

	// Explicit sweep removes expired p1 leaf and compresses parent + p2 into 1 node!
	removed := tree.EvictExpired()
	if removed == 0 {
		t.Fatal("expected EvictExpired to remove expired nodes")
	}
	st := tree.Stats()
	if st.NodeCount != 1 {
		t.Fatalf("expected compression to 1 node after p1 expiry, got %d nodes", st.NodeCount)
	}
	if id, n := tree.LongestPrefixMatch(p2); id != "b2" || n != 24 {
		t.Fatalf("p2 after compression got (%q, %d), want (b2, 24)", id, n)
	}

	// Advance past p2 TTL and verify full cleanup.
	clk.Advance(11 * time.Second)
	tree.EvictExpired()
	if st := tree.Stats(); st.NodeCount != 0 || st.LeafCount != 0 {
		t.Fatalf("expected empty tree after full TTL expiry, got %+v", st)
	}
}

func TestBackgroundJanitorRunsAndClosesCleanly(t *testing.T) {
	tree := New(Config{
		BlockSize:     8,
		MaxNodes:      100,
		TTL:           25 * time.Millisecond,
		EvictInterval: 15 * time.Millisecond,
	})
	defer tree.Close()

	tree.Insert([]byte("12345678abcdefgh"), "b1")
	deadline := time.Now().Add(500 * time.Millisecond)
	for time.Now().Before(deadline) {
		if tree.Stats().NodeCount == 0 {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("background janitor did not evict expired node; stats=%+v", tree.Stats())
}

func TestRemoveBackend(t *testing.T) {
	tree := New(Config{
		BlockSize: 8,
		MaxNodes:  100,
		TTL:       time.Minute,
	})
	defer tree.Close()

	p1 := []byte("SHARED01SHARED02UNIQUE11")
	p2 := []byte("SHARED01SHARED02UNIQUE22")
	tree.Insert(p1, "b1")
	tree.Insert(p2, "b2")

	tree.RemoveBackend("b1")
	if id, n := tree.LongestPrefixMatch(p1); id != "b2" || n != 16 {
		t.Fatalf("after removing b1, p1 got (%q, %d), want (b2, 16)", id, n)
	}
	if st := tree.Stats(); st.NodeCount != 1 {
		t.Fatalf("expected tree compressed to 1 node after RemoveBackend, got %d", st.NodeCount)
	}
}

func TestConcurrentAccessUnderRace(t *testing.T) {
	tree := New(Config{
		BlockSize:     16,
		MaxNodes:      256,
		TTL:           200 * time.Millisecond,
		EvictInterval: 20 * time.Millisecond,
	})
	defer tree.Close()

	const workers = 16
	const opsPerWorker = 1000
	sharedPrefix := bytes.Repeat([]byte("SystemPromptKV__"), 4) // 64 bytes

	var wg sync.WaitGroup
	var errCount atomic.Int64

	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			backend := fmt.Sprintf("vllm-%d", id%4)
			for i := 0; i < opsPerWorker; i++ {
				var prompt []byte
				if i%3 == 0 {
					prompt = append(append([]byte(nil), sharedPrefix...), []byte(fmt.Sprintf("conv-%04d-turn-%04d", id, i%50))...)
				} else {
					prompt = []byte(fmt.Sprintf("unique-w%02d-iter-%06d-payload-0123456789abcdef", id, i))
				}

				switch i % 5 {
				case 0, 1:
					tree.Insert(prompt, backend)
				case 2, 3:
					_, matchLen := tree.LongestPrefixMatch(prompt)
					if matchLen%16 != 0 || matchLen > len(prompt) {
						errCount.Add(1)
					}
				case 4:
					_, _ = tree.LongestPrefixMatchFilter(prompt, func(b string) bool { return b != "vllm-0" })
				}
			}
		}(w)
	}
	wg.Wait()

	if errCount.Load() != 0 {
		t.Fatalf("detected %d invalid match lengths under concurrent load", errCount.Load())
	}
	if st := tree.Stats(); st.NodeCount > 256 {
		t.Fatalf("NodeCount = %d exceeded MaxNodes=256", st.NodeCount)
	}
}

func BenchmarkLongestPrefixMatch(b *testing.B) {
	tree := New(Config{
		BlockSize: 64,
		MaxNodes:  100_000,
		TTL:       5 * time.Minute,
	})
	defer tree.Close()

	sys := bytes.Repeat([]byte("You are a helpful AI assistant. "), 32) // 1024 bytes
	for i := 0; i < 1000; i++ {
		p := append(append([]byte(nil), sys...), []byte(fmt.Sprintf("conversation-%06d-user-turn-with-extra-padding-for-blocks-0123456789", i))...)
		tree.Insert(p, fmt.Sprintf("vllm-%d", i%4))
	}

	query := append(append([]byte(nil), sys...), []byte("conversation-000500-user-turn-with-extra-padding-for-blocks-0123456789")...)

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		id, n := tree.LongestPrefixMatch(query)
		if id == "" || n < 1024 {
			b.Fatalf("unexpected match (%q, %d)", id, n)
		}
	}
}

func BenchmarkInsertExistingPath(b *testing.B) {
	tree := New(Config{
		BlockSize: 64,
		MaxNodes:  100_000,
		TTL:       5 * time.Minute,
	})
	defer tree.Close()

	prompt := bytes.Repeat([]byte("A"), 2048)
	tree.Insert(prompt, "vllm-1")

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		tree.Insert(prompt, "vllm-1")
	}
}
