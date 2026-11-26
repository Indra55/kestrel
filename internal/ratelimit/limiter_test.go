package ratelimit

import (
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"

	"kestrel/internal/config"
)

func TestEstimateTokensAndUsageParsing(t *testing.T) {
	if got := EstimateTokens(nil); got != 0 {
		t.Fatalf("EstimateTokens(nil) = %d, want 0", got)
	}

	sample := []byte("Hello, world! This is a prefix-aware LLM inference router.")
	toks := EstimateTokens(sample)
	// Real cl100k_base count is ~14 tokens; verify heuristic is in a tight realistic band.
	if toks < 10 || toks > 22 {
		t.Fatalf("EstimateTokens(%q) = %d, want within [10, 22]", sample, toks)
	}

	usageJSON := []byte(`{"id":"cmpl-1","usage":{"prompt_tokens":42,"completion_tokens":18,"total_tokens":60}}`)
	if total, ok := ExtractUsageTotalTokens(usageJSON); !ok || total != 60 {
		t.Fatalf("ExtractUsageTotalTokens got (%d, %v), want (60, true)", total, ok)
	}

	fallbackJSON := []byte(`{"usage":{"prompt_tokens":15,"completion_tokens":25}}`)
	if total, ok := ExtractUsageTotalTokens(fallbackJSON); !ok || total != 40 {
		t.Fatalf("ExtractUsageTotalTokens sum fallback got (%d, %v), want (40, true)", total, ok)
	}

	noUsage := []byte(`{"choices":[{"delta":{"content":"hi"}}]}`)
	if _, ok := ExtractUsageTotalTokens(noUsage); ok {
		t.Fatal("expected ok=false when usage field is absent")
	}
}

func TestLimiterTPMBucketRefillAndReconcile(t *testing.T) {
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

	lim := New(config.RateLimitConfig{
		Enabled:            true,
		DefaultTPM:         600, // 10 tokens/sec
		DefaultBurstTokens: 100,
		TenantTTL:          5 * time.Minute,
		Tenants: map[string]config.TenantLimit{
			"vip": {TPM: 6000, BurstTokens: 500},
		},
	}, WithNowFunc(clock))
	defer lim.Close()

	// 1. Consume 80 of 100 burst tokens.
	d := lim.Allow("tenant-a", 80)
	if !d.Allowed || d.Remaining != 20 || d.Limit != 600 {
		t.Fatalf("first Allow got %+v, want Allowed=true Remaining=20", d)
	}

	// 2. Requesting 50 tokens now should fail (only 20 left); RetryAfter = 3s (30 tokens @ 10/s).
	d = lim.Allow("tenant-a", 50)
	if d.Allowed {
		t.Fatalf("expected denial, got %+v", d)
	}
	if d.RetryAfter < 2900*time.Millisecond || d.RetryAfter > 3100*time.Millisecond {
		t.Fatalf("RetryAfter = %v, want ~3s", d.RetryAfter)
	}

	// Verify 429 response formatting & headers.
	rec := httptest.NewRecorder()
	WriteRateLimitExceeded(rec, d)
	if rec.Code != http.StatusTooManyRequests {
		t.Fatalf("status = %d, want 429", rec.Code)
	}
	if rec.Header().Get("Retry-After") != "3" {
		t.Fatalf("Retry-After header = %q, want \"3\"", rec.Header().Get("Retry-After"))
	}
	if rec.Header().Get("X-RateLimit-Limit-Tokens") != "600" {
		t.Fatalf("X-RateLimit-Limit-Tokens = %q, want \"600\"", rec.Header().Get("X-RateLimit-Limit-Tokens"))
	}

	// 3. Reconcile: actual usage for the first request was 130 tokens (50 more than estimated 80)
	// -> bucket drops from 20 to -30 (debt).
	lim.Reconcile("tenant-a", 80, 130)

	// After 3s (+30 tokens), bucket is back to 0, so a 10-token request still needs 1s more.
	advance(3 * time.Second)
	d = lim.Allow("tenant-a", 10)
	if d.Allowed {
		t.Fatalf("expected tenant-a to still be paying off reconciled debt, got %+v", d)
	}

	// After 1 more second (+10 tokens), bucket has 10 -> allowed!
	advance(1 * time.Second)
	d = lim.Allow("tenant-a", 10)
	if !d.Allowed {
		t.Fatalf("expected tenant-a allowed after repaying debt, got %+v", d)
	}

	// 4. Reconcile refund: overestimated 50 tokens, actual was 10 -> +40 refunded.
	advance(5 * time.Second) // +50 tokens
	d = lim.Allow("tenant-a", 50)
	if !d.Allowed {
		t.Fatalf("expected allowed, got %+v", d)
	}
	lim.Reconcile("tenant-a", 50, 10) // refunds 40
	d = lim.Allow("tenant-a", 40)
	if !d.Allowed {
		t.Fatalf("expected refunded 40 tokens to be available, got %+v", d)
	}

	// 5. VIP tenant has independent higher limits.
	vip := lim.Allow("vip", 400)
	if !vip.Allowed || vip.Limit != 6000 || vip.Remaining != 100 {
		t.Fatalf("vip Allow got %+v", vip)
	}

	// 6. Idle tenant eviction.
	advance(6 * time.Minute)
	if evicted := lim.EvictIdleTenants(); evicted != 2 {
		t.Fatalf("EvictIdleTenants = %d, want 2", evicted)
	}
}

func TestExtractTenantKey(t *testing.T) {
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	if k := ExtractTenantKey(req); k != "default" {
		t.Fatalf("got %q, want default", k)
	}
	req.Header.Set("X-API-Key", "key-x")
	if k := ExtractTenantKey(req); k != "key-x" {
		t.Fatalf("got %q, want key-x", k)
	}
	req.Header.Set("Authorization", "Bearer sk-12345")
	if k := ExtractTenantKey(req); k != "sk-12345" {
		t.Fatalf("got %q, want sk-12345", k)
	}
}

func TestLimiterConcurrentRace(t *testing.T) {
	lim := New(config.RateLimitConfig{
		Enabled:            true,
		DefaultTPM:         600_000,
		DefaultBurstTokens: 100_000,
		CleanupInterval:    20 * time.Millisecond,
		TenantTTL:          time.Minute,
	})
	defer lim.Close()

	var wg sync.WaitGroup
	for g := 0; g < 16; g++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			tenant := "shared-tenant"
			if id%2 == 0 {
				tenant = "tenant-even"
			}
			for i := 0; i < 500; i++ {
				d := lim.Allow(tenant, 50)
				if d.Allowed {
					lim.Reconcile(tenant, 50, 65)
				}
			}
		}(g)
	}
	wg.Wait()
}

func BenchmarkEstimateTokens(b *testing.B) {
	prompt := []byte("You are a senior systems engineer designing a prefix-aware KV-cache LLM inference router in Go with RadixAttention, bounded-load consistent hashing, and SSE streaming.")
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if EstimateTokens(prompt) == 0 {
			b.Fatal("unexpected 0")
		}
	}
}
