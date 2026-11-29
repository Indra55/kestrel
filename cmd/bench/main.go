package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"kestrel/internal/config"
	"kestrel/internal/metrics"
	"kestrel/internal/mockvllm"
	"kestrel/internal/proxy"
	"kestrel/internal/radix"
	"kestrel/internal/ratelimit"
	"kestrel/internal/router"
)

type benchConfig struct {
	targetURL      string
	backends       int
	cacheBlocks    int
	systemPrompts  int
	conversations  int
	turnsPerConv   int
	concurrency    int
	hitMs          int
	missMs         int
	uncachedPerKB  int
	outputTokens   int
	interTokenMs   int
	stream         bool
}

type sample struct {
	ttft      time.Duration
	total     time.Duration
	routerHit bool
	mockKVHit bool
	backend   string
	err       error
}

type summary struct {
	mode           string
	totalReqs      int
	errors         int
	elapsed        time.Duration
	routerHits     int
	mockKVHits     int
	p50TTFT        time.Duration
	p95TTFT        time.Duration
	p99TTFT        time.Duration
	meanTTFT       time.Duration
	backendCounts  map[string]int
}

func main() {
	var cfg benchConfig
	flag.StringVar(&cfg.targetURL, "target", "", "External kestrel base URL (if empty, runs self-contained Round-Robin vs Prefix-Aware comparison)")
	flag.IntVar(&cfg.backends, "backends", 3, "Number of mock-vllm backends in self-contained comparison mode")
	flag.IntVar(&cfg.cacheBlocks, "cache-blocks", 384, "Local LRU KV-cache capacity (blocks) per mock-vllm node")
	flag.IntVar(&cfg.systemPrompts, "system-prompts", 18, "Number of distinct shared system prompts (~2 KiB each)")
	flag.IntVar(&cfg.conversations, "conversations", 36, "Number of multi-turn conversations")
	flag.IntVar(&cfg.turnsPerConv, "turns", 5, "Number of turns per conversation")
	flag.IntVar(&cfg.concurrency, "concurrency", 12, "Concurrent client workers")
	flag.IntVar(&cfg.hitMs, "hit-ms", 20, "mock-vllm base TTFT (ms) on KV-cache hit")
	flag.IntVar(&cfg.missMs, "miss-ms", 300, "mock-vllm base TTFT (ms) on KV-cache miss")
	flag.IntVar(&cfg.uncachedPerKB, "uncached-ms-per-kb", 40, "mock-vllm extra prefill ms per KiB uncached")
	flag.IntVar(&cfg.outputTokens, "tokens", 8, "Simulated output tokens per response")
	flag.IntVar(&cfg.interTokenMs, "token-ms", 2, "Simulated inter-token SSE delay (ms)")
	flag.BoolVar(&cfg.stream, "stream", true, "Use SSE streaming (stream: true)")
	flag.Parse()

	totalReqs := cfg.conversations * cfg.turnsPerConv
	fmt.Printf("kestrel benchmark | workloads: %d shared system prompts, %d multi-turn conversations x %d turns = %d requests (concurrency=%d, stream=%v)\n\n",
		cfg.systemPrompts, cfg.conversations, cfg.turnsPerConv, totalReqs, cfg.concurrency, cfg.stream)

	if cfg.targetURL != "" {
		res := runWorkload(cfg.targetURL, "external", cfg)
		printSingleSummary(res)
		return
	}

	rr := runSelfContained("round_robin", cfg)
	prefix := runSelfContained("prefix", cfg)

	printComparisonTable(rr, prefix)
}

func runSelfContained(mode string, cfg benchConfig) summary {
	mockServers := make([]*httptest.Server, 0, cfg.backends)
	backendsCfg := make([]config.BackendConfig, 0, cfg.backends)

	for i := 1; i <= cfg.backends; i++ {
		id := fmt.Sprintf("vllm-%d", i)
		mv := mockvllm.New(mockvllm.Config{
			ID:              id,
			BlockSize:       64,
			MaxCacheBlocks:  cfg.cacheBlocks,
			HitBaseLatency:  time.Duration(cfg.hitMs) * time.Millisecond,
			MissBaseLatency: time.Duration(cfg.missMs) * time.Millisecond,
			UncachedPerKB:   time.Duration(cfg.uncachedPerKB) * time.Millisecond,
			OutputTokens:    cfg.outputTokens,
			InterTokenDelay: time.Duration(cfg.interTokenMs) * time.Millisecond,
		})
		ts := httptest.NewServer(mv.Handler())
		mockServers = append(mockServers, ts)
		backendsCfg = append(backendsCfg, config.BackendConfig{
			ID:          id,
			URL:         ts.URL,
			Weight:      1,
			MaxInFlight: 64,
		})
	}
	defer func() {
		for _, ts := range mockServers {
			ts.Close()
		}
	}()

	tree := radix.New(radix.Config{
		BlockSize: 64,
		MaxNodes:  100_000,
		TTL:       5 * time.Minute,
	})
	defer tree.Close()

	rt, err := router.New(backendsCfg, config.RoutingConfig{
		Mode:                   mode,
		MinPrefixMatchBytes:    128,
		MaxInFlightPerBackend:  64,
		HashPrefixBytes:        256,
		ConsistentHashReplicas: 150,
		BoundedLoadFactor:      1.25,
		CircuitBreakerFailures: 3,
		CircuitBreakerCooldown: 15 * time.Second,
	}, tree, router.WithDisableHealthCheck())
	if err != nil {
		fmt.Fprintf(os.Stderr, "router init failed: %v\n", err)
		os.Exit(1)
	}
	defer rt.Close()

	lim := ratelimit.New(config.RateLimitConfig{
		Enabled:            true,
		DefaultTPM:         10_000_000,
		DefaultBurstTokens: 2_000_000,
	})
	defer lim.Close()

	m := metrics.New()
	p := proxy.New(config.ProxyConfig{
		MaxIdleConns:        256,
		MaxIdleConnsPerHost: 128,
	}, rt, lim, m, nil)
	defer p.CloseIdleConnections()

	routerSrv := httptest.NewServer(p.Handler("/metrics"))
	defer routerSrv.Close()

	return runWorkload(routerSrv.URL, mode, cfg)
}

func buildSystemPrompts(n int) []string {
	prompts := make([]string, n)
	base := "You are a specialized enterprise assistant operating under strict architecture, security, and observability guidelines. " +
		"Always cite relevant subsystems, explain KV-cache memory locality, preserve low TTFT, and keep answers concise and accurate. "
	for i := 0; i < n; i++ {
		var sb strings.Builder
		fmt.Fprintf(&sb, "[TENANT_DOMAIN_%02d_POLICY] ", i)
		for sb.Len() < 2048 {
			fmt.Fprintf(&sb, "Domain-%02d rule %d: %s", i, sb.Len(), base)
		}
		prompts[i] = sb.String()
	}
	return prompts
}

func runWorkload(baseURL, mode string, cfg benchConfig) summary {
	sysPrompts := buildSystemPrompts(cfg.systemPrompts)

	client := &http.Client{
		Transport: &http.Transport{
			MaxIdleConns:        256,
			MaxIdleConnsPerHost: 256,
			IdleConnTimeout:     60 * time.Second,
		},
		Timeout: 30 * time.Second,
	}
	defer client.CloseIdleConnections()

	convCh := make(chan int, cfg.conversations)
	for c := 0; c < cfg.conversations; c++ {
		convCh <- c
	}
	close(convCh)

	totalExpected := cfg.conversations * cfg.turnsPerConv
	results := make([]sample, 0, totalExpected)
	var mu sync.Mutex
	var completed atomic.Int64

	startAll := time.Now()
	var wg sync.WaitGroup
	workers := cfg.concurrency
	if workers > cfg.conversations {
		workers = cfg.conversations
	}
	if workers < 1 {
		workers = 1
	}

	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for convID := range convCh {
				sys := sysPrompts[convID%len(sysPrompts)]
				history := []map[string]string{
					{"role": "system", "content": sys},
				}

				for turn := 1; turn <= cfg.turnsPerConv; turn++ {
					history = append(history, map[string]string{
						"role":    "user",
						"content": fmt.Sprintf("Conversation %d turn %d: Analyze KV-cache prefix reuse and latency tail behavior for this step.", convID, turn),
					})

					s := executeOne(client, baseURL, history, cfg.stream, fmt.Sprintf("bench-tenant-%d", convID%cfg.systemPrompts))
					completed.Add(1)

					mu.Lock()
					results = append(results, s)
					mu.Unlock()

					// Append assistant turn to simulate realistic growing multi-turn history.
					history = append(history, map[string]string{
						"role":    "assistant",
						"content": fmt.Sprintf("Assistant reply for conversation %d turn %d confirming prefix cache reuse.", convID, turn),
					})
				}
			}
		}()
	}

	wg.Wait()
	elapsed := time.Since(startAll)

	return summarize(mode, results, elapsed)
}

func executeOne(client *http.Client, baseURL string, messages []map[string]string, stream bool, tenant string) sample {
	body, _ := json.Marshal(map[string]any{
		"model":    "mock-llama-3-8b",
		"stream":   stream,
		"messages": messages,
	})

	req, err := http.NewRequest(http.MethodPost, strings.TrimRight(baseURL, "/")+"/v1/chat/completions", bytes.NewReader(body))
	if err != nil {
		return sample{err: err}
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+tenant)

	start := time.Now()
	resp, err := client.Do(req)
	if err != nil {
		return sample{err: err}
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		_, _ = io.ReadAll(resp.Body)
		return sample{err: fmt.Errorf("HTTP %d", resp.StatusCode)}
	}

	s := sample{
		backend:   resp.Header.Get(proxy.HeaderRouterBackend),
		routerHit: resp.Header.Get(proxy.HeaderRouterCacheHit) == "true",
		mockKVHit: resp.Header.Get(mockvllm.HeaderMockKVHit) == "true",
	}

	if stream {
		scanner := bufio.NewScanner(resp.Body)
		for scanner.Scan() {
			line := scanner.Text()
			if strings.HasPrefix(line, "data:") {
				if s.ttft == 0 {
					s.ttft = time.Since(start)
				}
				if strings.TrimSpace(line[5:]) == "[DONE]" {
					break
				}
			}
		}
		if err := scanner.Err(); err != nil {
			s.err = err
		}
	} else {
		_, err := io.ReadAll(resp.Body)
		s.ttft = time.Since(start)
		if err != nil {
			s.err = err
		}
	}
	s.total = time.Since(start)
	return s
}

func summarize(mode string, samples []sample, elapsed time.Duration) summary {
	sum := summary{
		mode:          mode,
		totalReqs:     len(samples),
		elapsed:       elapsed,
		backendCounts: make(map[string]int),
	}

	ttfts := make([]time.Duration, 0, len(samples))
	var totalTTFT time.Duration

	for _, s := range samples {
		if s.err != nil {
			sum.errors++
			continue
		}
		if s.routerHit {
			sum.routerHits++
		}
		if s.mockKVHit {
			sum.mockKVHits++
		}
		if s.backend != "" {
			sum.backendCounts[s.backend]++
		}
		ttfts = append(ttfts, s.ttft)
		totalTTFT += s.ttft
	}

	if len(ttfts) > 0 {
		sort.Slice(ttfts, func(i, j int) bool { return ttfts[i] < ttfts[j] })
		sum.p50TTFT = percentile(ttfts, 0.50)
		sum.p95TTFT = percentile(ttfts, 0.95)
		sum.p99TTFT = percentile(ttfts, 0.99)
		sum.meanTTFT = totalTTFT / time.Duration(len(ttfts))
	}
	return sum
}

func percentile(sorted []time.Duration, p float64) time.Duration {
	if len(sorted) == 0 {
		return 0
	}
	idx := int(math.Ceil(p*float64(len(sorted)))) - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return sorted[idx]
}

func pct(n, total int) float64 {
	if total == 0 {
		return 0
	}
	return 100.0 * float64(n) / float64(total)
}

func ms(d time.Duration) float64 {
	return float64(d) / float64(time.Millisecond)
}

func printSingleSummary(s summary) {
	okReqs := s.totalReqs - s.errors
	fmt.Printf("Mode: %s\n", s.mode)
	fmt.Printf("  Requests:             %d (errors: %d)\n", s.totalReqs, s.errors)
	fmt.Printf("  Elapsed:              %v (%.1f req/s)\n", s.elapsed.Round(time.Millisecond), float64(okReqs)/s.elapsed.Seconds())
	fmt.Printf("  Router Cache Hit:     %.1f%% (%d/%d)\n", pct(s.routerHits, okReqs), s.routerHits, okReqs)
	fmt.Printf("  Backend KV-Cache Hit: %.1f%% (%d/%d)\n", pct(s.mockKVHits, okReqs), s.mockKVHits, okReqs)
	fmt.Printf("  TTFT Mean:            %.1f ms\n", ms(s.meanTTFT))
	fmt.Printf("  TTFT p50:             %.1f ms\n", ms(s.p50TTFT))
	fmt.Printf("  TTFT p95:             %.1f ms\n", ms(s.p95TTFT))
	fmt.Printf("  TTFT p99:             %.1f ms\n", ms(s.p99TTFT))
	fmt.Printf("  Backend Distribution: %v\n", s.backendCounts)
}

func printComparisonTable(rr, prefix summary) {
	rrOK := rr.totalReqs - rr.errors
	prOK := prefix.totalReqs - prefix.errors

	speedup := func(a, b time.Duration) string {
		if b <= 0 {
			return "n/a"
		}
		return fmt.Sprintf("%.2fx faster", float64(a)/float64(b))
	}

	fmt.Println("================================================================================")
	fmt.Printf("%-26s | %-18s | %-18s | %-14s\n", "Metric", "Round-Robin", "Prefix-Aware", "Improvement")
	fmt.Println("--------------------------------------------------------------------------------")
	fmt.Printf("%-26s | %-18d | %-18d | %s\n", "Completed Requests", rrOK, prOK, fmt.Sprintf("errors: %d/%d", rr.errors, prefix.errors))
	fmt.Printf("%-26s | %-18s | %-18s | %s\n", "Router Cache Hit Rate",
		fmt.Sprintf("%.1f%%", pct(rr.routerHits, rrOK)),
		fmt.Sprintf("%.1f%%", pct(prefix.routerHits, prOK)),
		fmt.Sprintf("+%.1f pp", pct(prefix.routerHits, prOK)-pct(rr.routerHits, rrOK)),
	)
	fmt.Printf("%-26s | %-18s | %-18s | %s\n", "Backend KV-Cache Hit Rate",
		fmt.Sprintf("%.1f%%", pct(rr.mockKVHits, rrOK)),
		fmt.Sprintf("%.1f%%", pct(prefix.mockKVHits, prOK)),
		fmt.Sprintf("+%.1f pp", pct(prefix.mockKVHits, prOK)-pct(rr.mockKVHits, rrOK)),
	)
	fmt.Printf("%-26s | %-18s | %-18s | %s\n", "TTFT Mean",
		fmt.Sprintf("%.1f ms", ms(rr.meanTTFT)),
		fmt.Sprintf("%.1f ms", ms(prefix.meanTTFT)),
		speedup(rr.meanTTFT, prefix.meanTTFT),
	)
	fmt.Printf("%-26s | %-18s | %-18s | %s\n", "TTFT p50",
		fmt.Sprintf("%.1f ms", ms(rr.p50TTFT)),
		fmt.Sprintf("%.1f ms", ms(prefix.p50TTFT)),
		speedup(rr.p50TTFT, prefix.p50TTFT),
	)
	fmt.Printf("%-26s | %-18s | %-18s | %s\n", "TTFT p95",
		fmt.Sprintf("%.1f ms", ms(rr.p95TTFT)),
		fmt.Sprintf("%.1f ms", ms(prefix.p95TTFT)),
		speedup(rr.p95TTFT, prefix.p95TTFT),
	)
	fmt.Printf("%-26s | %-18s | %-18s | %s\n", "TTFT p99",
		fmt.Sprintf("%.1f ms", ms(rr.p99TTFT)),
		fmt.Sprintf("%.1f ms", ms(prefix.p99TTFT)),
		speedup(rr.p99TTFT, prefix.p99TTFT),
	)
	fmt.Printf("%-26s | %-18s | %-18s | %s\n", "Throughput",
		fmt.Sprintf("%.1f req/s", float64(rrOK)/rr.elapsed.Seconds()),
		fmt.Sprintf("%.1f req/s", float64(prOK)/prefix.elapsed.Seconds()),
		fmt.Sprintf("%.2fx", (float64(prOK)/prefix.elapsed.Seconds())/(float64(rrOK)/rr.elapsed.Seconds())),
	)
	fmt.Println("================================================================================")
	fmt.Printf("Round-Robin backend distribution:  %v\n", rr.backendCounts)
	fmt.Printf("Prefix-Aware backend distribution: %v\n", prefix.backendCounts)
}
