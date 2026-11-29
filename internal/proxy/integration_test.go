package proxy_test

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"kestrel/internal/config"
	"kestrel/internal/metrics"
	"kestrel/internal/mockvllm"
	"kestrel/internal/proxy"
	"kestrel/internal/radix"
	"kestrel/internal/ratelimit"
	"kestrel/internal/router"
)

type sseResult struct {
	status       int
	backend      string
	routerHit    string
	mockKVHit    string
	prefixMatch  string
	ttft         time.Duration
	chunks       int
	sawDone      bool
}

func sendSSEChat(t *testing.T, url string, messages []map[string]string) sseResult {
	t.Helper()
	payload, _ := json.Marshal(map[string]any{
		"model":    "mock-llama-3-8b",
		"stream":   true,
		"messages": messages,
	})

	start := time.Now()
	resp, err := http.Post(url+"/v1/chat/completions", "application/json", bytes.NewReader(payload))
	if err != nil {
		t.Fatalf("POST failed: %v", err)
	}
	defer resp.Body.Close()

	res := sseResult{
		status:      resp.StatusCode,
		backend:     resp.Header.Get(proxy.HeaderRouterBackend),
		routerHit:   resp.Header.Get(proxy.HeaderRouterCacheHit),
		mockKVHit:   resp.Header.Get(mockvllm.HeaderMockKVHit),
		prefixMatch: resp.Header.Get(proxy.HeaderRouterPrefixMatchBytes),
	}

	if resp.StatusCode != http.StatusOK {
		_, _ = io.ReadAll(resp.Body)
		return res
	}

	scanner := bufio.NewScanner(resp.Body)
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		if res.ttft == 0 {
			res.ttft = time.Since(start)
		}
		data := strings.TrimSpace(line[5:])
		if data == "[DONE]" {
			res.sawDone = true
			break
		}
		res.chunks++
	}
	if err := scanner.Err(); err != nil {
		t.Fatalf("SSE scan error: %v", err)
	}
	return res
}

func TestIntegrationThreeMockVLLMSharedPrefixAndFailover(t *testing.T) {
	// Spin up 3 realistic mock-vllm instances (fast enough for CI, clear hit vs miss delta).
	servers := make(map[string]*httptest.Server, 3)
	backendsCfg := make([]config.BackendConfig, 0, 3)

	for i := 1; i <= 3; i++ {
		id := fmt.Sprintf("vllm-%d", i)
		mv := mockvllm.New(mockvllm.Config{
			ID:              id,
			BlockSize:       64,
			MaxCacheBlocks:  2048,
			HitBaseLatency:  10 * time.Millisecond,
			MissBaseLatency: 120 * time.Millisecond,
			UncachedPerKB:   20 * time.Millisecond,
			OutputTokens:    5,
			InterTokenDelay: 2 * time.Millisecond,
		})
		ts := httptest.NewServer(mv.Handler())
		servers[id] = ts
		backendsCfg = append(backendsCfg, config.BackendConfig{
			ID:          id,
			URL:         ts.URL,
			Weight:      1,
			MaxInFlight: 32,
		})
	}
	defer func() {
		for _, ts := range servers {
			ts.Close()
		}
	}()

	tree := radix.New(radix.Config{
		BlockSize: 64,
		MaxNodes:  10_000,
		TTL:       5 * time.Minute,
	})
	defer tree.Close()

	rt, err := router.New(backendsCfg, config.RoutingConfig{
		Mode:                   "prefix",
		MinPrefixMatchBytes:    128,
		MaxInFlightPerBackend:  32,
		HashPrefixBytes:        256,
		ConsistentHashReplicas: 150,
		BoundedLoadFactor:      1.25,
		HealthCheckPath:        "/health",
		HealthCheckInterval:    100 * time.Millisecond,
		HealthCheckTimeout:     100 * time.Millisecond,
		CircuitBreakerFailures: 1,
		CircuitBreakerCooldown: 5 * time.Second,
	}, tree)
	if err != nil {
		t.Fatalf("router.New: %v", err)
	}
	defer rt.Close()

	lim := ratelimit.New(config.RateLimitConfig{
		Enabled:            true,
		DefaultTPM:         500_000,
		DefaultBurstTokens: 100_000,
	})
	defer lim.Close()

	m := metrics.New()
	p := proxy.New(config.ProxyConfig{}, rt, lim, m, nil)
	defer p.CloseIdleConnections()

	routerSrv := httptest.NewServer(p.Handler("/metrics"))
	defer routerSrv.Close()

	systemPrompt := strings.Repeat("You are an expert distributed systems engineer specializing in LLM inference and PagedAttention KV caching. ", 10)

	// 1. Cold request: Cache Miss -> establishes prefix on one of the 3 nodes.
	cold := sendSSEChat(t, routerSrv.URL, []map[string]string{
		{"role": "system", "content": systemPrompt},
		{"role": "user", "content": "Turn 1: Explain prefix caching."},
	})
	if cold.status != http.StatusOK || !cold.sawDone || cold.chunks == 0 {
		t.Fatalf("cold request failed: %+v", cold)
	}
	if cold.routerHit != "false" || cold.mockKVHit != "false" {
		t.Fatalf("expected cold miss on both router & backend, got %+v", cold)
	}
	pinnedID := cold.backend

	// Wait briefly for async radix update to land.
	deadline := time.Now().Add(500 * time.Millisecond)
	for time.Now().Before(deadline) {
		if tree.Stats().NodeCount > 0 {
			break
		}
		time.Sleep(5 * time.Millisecond)
	}

	// 2. Subsequent shared-prefix requests (multi-turn & new user turns) MUST pin
	// to pinnedID with both router cache hit and backend KV hit, and much faster TTFT!
	for turn := 2; turn <= 5; turn++ {
		warm := sendSSEChat(t, routerSrv.URL, []map[string]string{
			{"role": "system", "content": systemPrompt},
			{"role": "user", "content": fmt.Sprintf("Turn %d: Follow-up question about KV eviction.", turn)},
		})
		if warm.status != http.StatusOK || !warm.sawDone {
			t.Fatalf("turn %d failed: %+v", turn, warm)
		}
		if warm.backend != pinnedID {
			t.Fatalf("turn %d routed to %q, expected pinned %q", turn, warm.backend, pinnedID)
		}
		if warm.routerHit != "true" || warm.mockKVHit != "true" {
			t.Fatalf("turn %d expected router+backend KV hit, got %+v", turn, warm)
		}
		if warm.ttft >= cold.ttft {
			t.Fatalf("turn %d warm TTFT (%v) was not faster than cold TTFT (%v)", turn, warm.ttft, cold.ttft)
		}
	}

	// 3. Kill the pinned backend and verify clean failover to a surviving backend!
	servers[pinnedID].Close()
	rt.CheckHealthNow(context.Background())

	failoverCold := sendSSEChat(t, routerSrv.URL, []map[string]string{
		{"role": "system", "content": systemPrompt},
		{"role": "user", "content": "Turn 6 after node death."},
	})
	if failoverCold.status != http.StatusOK || !failoverCold.sawDone {
		t.Fatalf("failover request failed: %+v", failoverCold)
	}
	if failoverCold.backend == pinnedID {
		t.Fatalf("routed to dead backend %q after failover", pinnedID)
	}
	newPinnedID := failoverCold.backend

	// Wait briefly for async radix update on the new backend.
	time.Sleep(30 * time.Millisecond)

	// Next turn with same shared prefix should now hit the new surviving backend's warm KV cache!
	failoverWarm := sendSSEChat(t, routerSrv.URL, []map[string]string{
		{"role": "system", "content": systemPrompt},
		{"role": "user", "content": "Turn 7 confirming new node pinning."},
	})
	if failoverWarm.status != http.StatusOK || !failoverWarm.sawDone {
		t.Fatalf("post-failover warm request failed: %+v", failoverWarm)
	}
	if failoverWarm.backend != newPinnedID {
		t.Fatalf("post-failover turn routed to %q, expected new pinned %q", failoverWarm.backend, newPinnedID)
	}
	if failoverWarm.routerHit != "true" || failoverWarm.mockKVHit != "true" {
		t.Fatalf("post-failover warm turn expected cache hit, got %+v", failoverWarm)
	}
}
