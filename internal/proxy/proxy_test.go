package proxy

import (
	"bufio"
	"bytes"
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"kestrel/internal/config"
	"kestrel/internal/metrics"
	"kestrel/internal/radix"
	"kestrel/internal/ratelimit"
	"kestrel/internal/router"
)

func TestProxyPrefixCachingHeadersAndMetrics(t *testing.T) {
	var seenBody []byte
	backendHandler := func(id string) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/health" {
				w.WriteHeader(http.StatusOK)
				return
			}
			body, _ := io.ReadAll(r.Body)
			seenBody = body
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_, _ = fmt.Fprintf(w, `{"id":"%s-resp","choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":30,"completion_tokens":10,"total_tokens":40}}`, id)
		})
	}

	b1 := httptest.NewServer(backendHandler("b1"))
	defer b1.Close()
	b2 := httptest.NewServer(backendHandler("b2"))
	defer b2.Close()

	tree := radix.New(radix.Config{BlockSize: 32, MaxNodes: 1000, TTL: time.Minute})
	defer tree.Close()

	rt, err := router.New(
		[]config.BackendConfig{
			{ID: "b1", URL: b1.URL, Weight: 1, MaxInFlight: 10},
			{ID: "b2", URL: b2.URL, Weight: 1, MaxInFlight: 10},
		},
		config.RoutingConfig{
			Mode:                   "prefix",
			MinPrefixMatchBytes:    64,
			MaxInFlightPerBackend:  10,
			HashPrefixBytes:        128,
			ConsistentHashReplicas: 50,
			BoundedLoadFactor:      1.25,
		},
		tree,
		router.WithDisableHealthCheck(),
	)
	if err != nil {
		t.Fatalf("router.New: %v", err)
	}
	defer rt.Close()

	lim := ratelimit.New(config.RateLimitConfig{
		Enabled:            true,
		DefaultTPM:         60_000,
		DefaultBurstTokens: 10_000,
	})
	defer lim.Close()

	m := metrics.New()
	p := New(config.ProxyConfig{}, rt, lim, m, nil)
	defer p.CloseIdleConnections()

	srv := httptest.NewServer(p.Handler("/metrics"))
	defer srv.Close()

	sharedSys := strings.Repeat("Shared system prompt block for KV cache prefix routing. ", 4)
	req1Body := fmt.Sprintf(`{"model":"llama3","messages":[{"role":"system","content":%q},{"role":"user","content":"turn one"}]}`, sharedSys)
	req2Body := fmt.Sprintf(`{"model":"llama3","messages":[{"role":"system","content":%q},{"role":"user","content":"turn two"}]}`, sharedSys)

	// Request 1: Cache Miss
	resp1, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(req1Body))
	if err != nil {
		t.Fatalf("req1 failed: %v", err)
	}
	_, _ = io.ReadAll(resp1.Body)
	_ = resp1.Body.Close()

	if resp1.StatusCode != http.StatusOK {
		t.Fatalf("req1 status = %d, want 200", resp1.StatusCode)
	}
	if string(seenBody) != req1Body {
		t.Fatalf("forwarded body mutated:\ngot:  %s\nwant: %s", seenBody, req1Body)
	}
	pinned := resp1.Header.Get(HeaderRouterBackend)
	if pinned == "" {
		t.Fatal("missing X-Router-Backend header")
	}
	if resp1.Header.Get(HeaderRouterCacheHit) != "false" {
		t.Fatalf("req1 X-Router-Cache-Hit = %q, want false", resp1.Header.Get(HeaderRouterCacheHit))
	}

	// Wait briefly for async radix insertion to complete.
	deadline := time.Now().Add(500 * time.Millisecond)
	for time.Now().Before(deadline) {
		if tree.Stats().NodeCount > 0 {
			break
		}
		time.Sleep(5 * time.Millisecond)
	}

	// Request 2: Shared system prompt -> Cache Hit on same backend!
	resp2, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(req2Body))
	if err != nil {
		t.Fatalf("req2 failed: %v", err)
	}
	_, _ = io.ReadAll(resp2.Body)
	_ = resp2.Body.Close()

	if resp2.Header.Get(HeaderRouterBackend) != pinned {
		t.Fatalf("req2 backend = %q, want pinned %q", resp2.Header.Get(HeaderRouterBackend), pinned)
	}
	if resp2.Header.Get(HeaderRouterCacheHit) != "true" {
		t.Fatalf("req2 X-Router-Cache-Hit = %q, want true", resp2.Header.Get(HeaderRouterCacheHit))
	}
	if resp2.Header.Get(HeaderRouterPrefixMatchBytes) == "0" {
		t.Fatal("expected non-zero X-Router-Prefix-Match-Bytes on cache hit")
	}

	// Verify Prometheus /metrics exposition contains all required metrics.
	mResp, err := http.Get(srv.URL + "/metrics")
	if err != nil {
		t.Fatalf("GET /metrics failed: %v", err)
	}
	mBody, _ := io.ReadAll(mResp.Body)
	_ = mResp.Body.Close()

	mText := string(mBody)
	for _, metricName := range []string{
		"kestrel_requests_total",
		"kestrel_ttft_seconds",
		"kestrel_prefix_match_ratio",
		"kestrel_backend_inflight",
		"kestrel_ratelimit_rejected_total",
	} {
		if !strings.Contains(mText, metricName) {
			t.Fatalf("expected /metrics to expose %q", metricName)
		}
	}
}

func TestProxyZeroBufferSSEStreamingAndClientCancellation(t *testing.T) {
	chunk1Received := make(chan struct{})
	upstreamCancelled := make(chan struct{})
	var reqCount atomic.Int32

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := reqCount.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher := w.(http.Flusher)

		if n == 1 {
			// Stream test: write chunk 1, flush, then WAIT until client confirms
			// it received chunk 1 before sending chunk 2 + usage + [DONE].
			_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n"))
			flusher.Flush()

			select {
			case <-chunk1Received:
			case <-time.After(2 * time.Second):
				return
			}

			_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}],\"usage\":{\"total_tokens\":90}}\n\n"))
			flusher.Flush()
			_, _ = w.Write([]byte("data: [DONE]\n\n"))
			flusher.Flush()
			return
		}

		// Cancellation test: send chunk 1 then wait for client disconnect.
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"start\"}}]}\n\n"))
		flusher.Flush()
		<-r.Context().Done()
		close(upstreamCancelled)
	}))
	defer backend.Close()

	tree := radix.New(radix.Config{BlockSize: 32, MaxNodes: 100})
	defer tree.Close()

	rt, err := router.New(
		[]config.BackendConfig{{ID: "b1", URL: backend.URL, MaxInFlight: 10}},
		config.RoutingConfig{
			Mode:                   "prefix",
			MinPrefixMatchBytes:    64,
			MaxInFlightPerBackend:  10,
			CircuitBreakerFailures: 1, // Even 1 backend failure would trip circuit!
			CircuitBreakerCooldown: time.Minute,
		},
		tree,
		router.WithDisableHealthCheck(),
	)
	if err != nil {
		t.Fatalf("router.New: %v", err)
	}
	defer rt.Close()

	// Tight burst=100 so SSE reconciled usage of 90 leaves only 10 tokens!
	lim := ratelimit.New(config.RateLimitConfig{
		Enabled:            true,
		DefaultTPM:         60, // 1 token/sec
		DefaultBurstTokens: 100,
	})
	defer lim.Close()

	m := metrics.New()
	p := New(config.ProxyConfig{}, rt, lim, m, nil)
	defer p.CloseIdleConnections()

	srv := httptest.NewServer(p.Handler("/metrics"))
	defer srv.Close()

	// 1. Zero-buffering SSE test + usage reconciliation.
	body := `{"model":"test","stream":true,"messages":[{"role":"user","content":"hi"}]}`
	req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer sse-tenant")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("SSE request failed: %v", err)
	}
	reader := bufio.NewReader(resp.Body)
	line1, err := reader.ReadString('\n')
	if err != nil {
		t.Fatalf("failed reading chunk 1 before chunk 2 was generated (proxy buffered!): %v", err)
	}
	if !strings.Contains(line1, `"Hello"`) {
		t.Fatalf("unexpected chunk 1: %q", line1)
	}
	// Signal backend that chunk 1 arrived immediately!
	close(chunk1Received)

	rest, _ := io.ReadAll(reader)
	_ = resp.Body.Close()
	if !strings.Contains(string(rest), `[DONE]`) {
		t.Fatalf("expected [DONE] in remaining SSE stream, got %q", string(rest))
	}

	// Verify SSE final-chunk usage reconciliation deducted 90 tokens: a 50-token request must now get 429!
	bigPrompt := strings.Repeat("word ", 60)
	req429, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions",
		bytes.NewBufferString(fmt.Sprintf(`{"messages":[{"role":"user","content":%q}]}`, bigPrompt)))
	req429.Header.Set("Authorization", "Bearer sse-tenant")
	resp429, err := http.DefaultClient.Do(req429)
	if err != nil {
		t.Fatalf("429 check failed: %v", err)
	}
	_ = resp429.Body.Close()
	if resp429.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("status = %d, want 429 after SSE usage reconciliation", resp429.StatusCode)
	}
	if resp429.Header.Get("Retry-After") == "" {
		t.Fatal("missing Retry-After header on 429")
	}

	// 2. Client mid-stream disconnect must cancel upstream context & NOT trip circuit breaker.
	ctx, cancel := context.WithCancel(context.Background())
	req2, _ := http.NewRequestWithContext(ctx, http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(body))
	req2.Header.Set("Authorization", "Bearer other-tenant")

	resp2, err := http.DefaultClient.Do(req2)
	if err != nil {
		t.Fatalf("SSE cancel request failed: %v", err)
	}
	r2 := bufio.NewReader(resp2.Body)
	if _, err := r2.ReadString('\n'); err != nil {
		t.Fatalf("read first chunk before cancel: %v", err)
	}
	cancel()
	_ = resp2.Body.Close()

	select {
	case <-upstreamCancelled:
	case <-time.After(2 * time.Second):
		t.Fatal("upstream backend context was not cancelled on client disconnect")
	}

	// Backend must still be healthy (client cancel did not trip circuit breaker).
	snaps := rt.Backends()
	if len(snaps) != 1 || !snaps[0].Healthy {
		t.Fatalf("client disconnect should not mark backend unhealthy: %+v", snaps)
	}
}
