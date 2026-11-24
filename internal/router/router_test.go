package router

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"kestrel/internal/config"
	"kestrel/internal/radix"
)

func TestExtractRequestInfoDoesNotMutateRawBody(t *testing.T) {
	chatBody := []byte(`{"model":"llama-3","stream":true,"max_tokens":128,"messages":[{"role":"system","content":"You are concise."},{"role":"user","content":[{"type":"text","text":"Explain "},{"type":"text","text":"KV cache."}]}]}`)
	origCopy := append([]byte(nil), chatBody...)

	info := ExtractRequestInfo(chatBody)
	if !bytes.Equal(chatBody, origCopy) {
		t.Fatal("raw chatBody was mutated during extraction")
	}
	if !info.Stream {
		t.Fatal("expected Stream=true")
	}
	if info.Model != "llama-3" || info.MaxTokens != 128 {
		t.Fatalf("unexpected model/max_tokens: %+v", info)
	}
	want := "system: You are concise.\nuser: Explain KV cache."
	if string(info.Prompt) != want {
		t.Fatalf("chat Prompt = %q, want %q", string(info.Prompt), want)
	}

	compBody := []byte(`{"model":"llama-3","prompt":"Once upon a time"}`)
	cInfo := ExtractRequestInfo(compBody)
	if string(cInfo.Prompt) != "Once upon a time" {
		t.Fatalf("completions Prompt = %q, want %q", string(cInfo.Prompt), "Once upon a time")
	}
}

func TestRouterPrefixHitMissAndSaturationFallback(t *testing.T) {
	tree := radix.New(radix.Config{BlockSize: 32, MaxNodes: 1000, TTL: time.Minute})
	defer tree.Close()

	backends := []config.BackendConfig{
		{ID: "vllm-1", URL: "http://127.0.0.1:18001", Weight: 1, MaxInFlight: 2},
		{ID: "vllm-2", URL: "http://127.0.0.1:18002", Weight: 1, MaxInFlight: 2},
		{ID: "vllm-3", URL: "http://127.0.0.1:18003", Weight: 1, MaxInFlight: 2},
	}
	rcfg := config.RoutingConfig{
		Mode:                   "prefix",
		MinPrefixMatchBytes:    64,
		MaxInFlightPerBackend:  2,
		HashPrefixBytes:        128,
		ConsistentHashReplicas: 100,
		BoundedLoadFactor:      1.25,
		CircuitBreakerFailures: 2,
		CircuitBreakerCooldown: 10 * time.Second,
	}

	r, err := New(backends, rcfg, tree, WithDisableHealthCheck())
	if err != nil {
		t.Fatalf("New router failed: %v", err)
	}
	defer r.Close()

	sharedSys := bytes.Repeat([]byte("SYSTEM_PROMPT_BLOCK_0123456789AB"), 4) // 128 bytes
	turn1 := append(append([]byte(nil), sharedSys...), []byte("user: what is paged attention?")...)
	turn2 := append(append([]byte(nil), sharedSys...), []byte("user: how does radix attention help?")...)

	// 1. First request is a Cache Miss -> routed via consistent hashing.
	d1, err := r.Route(turn1)
	if err != nil {
		t.Fatalf("Route turn1 failed: %v", err)
	}
	if d1.CacheHit {
		t.Fatal("expected CacheHit=false on cold tree")
	}
	pinnedID := d1.Backend.ID

	// Record prefix asynchronously (simulating response start) and wait briefly for worker.
	r.RecordPrefixAsync(turn1, pinnedID)
	d1.Release()

	deadline := time.Now().Add(500 * time.Millisecond)
	for time.Now().Before(deadline) {
		if id, n := tree.LongestPrefixMatch(turn2); id == pinnedID && n >= 128 {
			break
		}
		time.Sleep(5 * time.Millisecond)
	}

	// 2. Second request with shared prefix hits the exact same backend!
	d2, err := r.Route(turn2)
	if err != nil {
		t.Fatalf("Route turn2 failed: %v", err)
	}
	if !d2.CacheHit {
		t.Fatalf("expected CacheHit=true on warm prefix, got miss (matchBytes=%d)", d2.PrefixMatchBytes)
	}
	if d2.Backend.ID != pinnedID {
		t.Fatalf("expected pinned backend %q, got %q", pinnedID, d2.Backend.ID)
	}
	if d2.PrefixMatchBytes < 128 {
		t.Fatalf("PrefixMatchBytes = %d, want >= 128", d2.PrefixMatchBytes)
	}

	// 3. Saturate pinnedID (MaxInFlight=2): d2 holds 1 slot, d3 takes 2nd slot.
	d3, err := r.Route(turn2)
	if err != nil || !d3.CacheHit || d3.Backend.ID != pinnedID {
		t.Fatalf("d3 got (%v, hit=%v, id=%v), want hit on %q", err, d3.CacheHit, d3.Backend.ID, pinnedID)
	}

	// 4. Next request sees pinnedID saturated -> must spill over to another healthy node as Cache Miss.
	d4, err := r.Route(turn2)
	if err != nil {
		t.Fatalf("d4 spillover failed: %v", err)
	}
	if d4.CacheHit {
		t.Fatal("expected CacheHit=false when cached backend is saturated")
	}
	if d4.Backend.ID == pinnedID {
		t.Fatalf("expected spillover off saturated backend %q", pinnedID)
	}

	d2.Release()
	d3.Release()
	d4.Release()

	// Verify in-flight counters returned cleanly to 0.
	for _, snap := range r.Backends() {
		if snap.InFlight != 0 || snap.ActiveKVBytes != 0 {
			t.Fatalf("leaked backend load on %s: %+v", snap.ID, snap)
		}
	}
}

func TestRouterPassiveCircuitBreakerAndActiveHealthChecks(t *testing.T) {
	var b1Healthy atomic.Bool
	b1Healthy.Store(true)

	srv1 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if b1Healthy.Load() {
			w.WriteHeader(http.StatusOK)
			return
		}
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	defer srv1.Close()

	srv2 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	defer srv2.Close()

	now := time.Unix(1_700_000_000, 0)
	var mu sync.Mutex
	clock := func() time.Time {
		mu.Lock()
		defer mu.Unlock()
		return now
	}
	advance := func(d time.Duration) {
		mu.Lock()
		now = now.Add(d)
		mu.Unlock()
	}

	tree := radix.New(radix.Config{BlockSize: 16, MaxNodes: 100})
	defer tree.Close()

	r, err := New(
		[]config.BackendConfig{
			{ID: "b1", URL: srv1.URL, MaxInFlight: 10},
			{ID: "b2", URL: srv2.URL, MaxInFlight: 10},
		},
		config.RoutingConfig{
			Mode:                   "prefix",
			MinPrefixMatchBytes:    16,
			MaxInFlightPerBackend:  10,
			HashPrefixBytes:        64,
			ConsistentHashReplicas: 50,
			BoundedLoadFactor:      1.25,
			HealthCheckPath:        "/health",
			HealthCheckTimeout:     time.Second,
			CircuitBreakerFailures: 2,
			CircuitBreakerCooldown: 10 * time.Second,
		},
		tree,
		WithNowFunc(clock),
		WithDisableHealthCheck(),
	)
	if err != nil {
		t.Fatalf("New router: %v", err)
	}
	defer r.Close()

	prompt := []byte("0123456789abcdef0123456789abcdef")
	tree.Insert(prompt, "b1")

	// Trip passive circuit breaker on b1 (2 consecutive failures).
	if tripped := r.RecordFailure("b1"); tripped {
		t.Fatal("should not trip on 1st failure")
	}
	if tripped := r.RecordFailure("b1"); !tripped {
		t.Fatal("expected circuit breaker to trip on 2nd failure")
	}

	// Route must avoid b1 while circuit is open.
	d, err := r.Route(prompt)
	if err != nil {
		t.Fatalf("Route failed: %v", err)
	}
	if d.Backend.ID != "b2" {
		t.Fatalf("expected failover to b2 while b1 circuit open, got %q", d.Backend.ID)
	}
	d.Release()

	// Advance past cooldown -> half-open allows b1 again; success closes circuit.
	advance(11 * time.Second)
	d, err = r.Route(prompt)
	if err != nil {
		t.Fatalf("Route after cooldown failed: %v", err)
	}
	if d.Backend.ID != "b1" || !d.CacheHit {
		t.Fatalf("expected half-open cache hit on b1, got (%q, hit=%v)", d.Backend.ID, d.CacheHit)
	}
	r.RecordSuccess("b1")
	d.Release()

	// Active /health check marks b1 unhealthy when endpoint returns 503.
	b1Healthy.Store(false)
	r.CheckHealthNow(context.Background())

	d, err = r.Route(prompt)
	if err != nil {
		t.Fatalf("Route with b1 health=503 failed: %v", err)
	}
	if d.Backend.ID != "b2" {
		t.Fatalf("expected failover to b2 after failed /health probe, got %q", d.Backend.ID)
	}
	d.Release()

	// Active /health recovery brings b1 back online.
	b1Healthy.Store(true)
	r.CheckHealthNow(context.Background())
	d, err = r.Route(prompt)
	if err != nil || d.Backend.ID != "b1" {
		t.Fatalf("expected b1 back online after healthy probe, got (%v, %v)", d, err)
	}
	d.Release()
}

func TestRouterRoundRobinAndConcurrentRace(t *testing.T) {
	backends := []config.BackendConfig{
		{ID: "b1", URL: "http://127.0.0.1:18011", MaxInFlight: 50},
		{ID: "b2", URL: "http://127.0.0.1:18012", MaxInFlight: 50},
		{ID: "b3", URL: "http://127.0.0.1:18013", MaxInFlight: 50},
	}
	r, err := New(backends, config.RoutingConfig{
		Mode:                  "round_robin",
		MaxInFlightPerBackend: 50,
	}, nil, WithDisableHealthCheck())
	if err != nil {
		t.Fatalf("New rr router: %v", err)
	}
	defer r.Close()

	counts := map[string]int{}
	for i := 0; i < 9; i++ {
		d, err := r.Route([]byte("hello"))
		if err != nil {
			t.Fatalf("rr Route failed: %v", err)
		}
		counts[d.Backend.ID]++
		d.Release()
	}
	for _, b := range backends {
		if counts[b.ID] != 3 {
			t.Fatalf("round-robin uneven: %+v", counts)
		}
	}

	// Concurrent prefix-aware stress test under -race.
	tree := radix.New(radix.Config{BlockSize: 32, MaxNodes: 512, TTL: time.Minute})
	defer tree.Close()
	pr, err := New(backends, config.RoutingConfig{
		Mode:                   "prefix",
		MinPrefixMatchBytes:    64,
		MaxInFlightPerBackend:  4,
		HashPrefixBytes:        128,
		ConsistentHashReplicas: 50,
		BoundedLoadFactor:      1.25,
	}, tree, WithDisableHealthCheck())
	if err != nil {
		t.Fatalf("New prefix router: %v", err)
	}
	defer pr.Close()

	var wg sync.WaitGroup
	for w := 0; w < 12; w++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := 0; i < 200; i++ {
				p := []byte(fmt.Sprintf("shared-prefix-group-%02d-padding-0123456789abcdef0123456789abcdef-turn-%d", id%3, i))
				d, err := pr.Route(p)
				if err != nil {
					if !errors.Is(err, ErrAllBackendsSaturated) {
						t.Errorf("unexpected route error: %v", err)
					}
					continue
				}
				pr.RecordPrefixAsync(p, d.Backend.ID)
				d.Release()
			}
		}(w)
	}
	wg.Wait()
}
