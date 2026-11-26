package ratelimit

import (
	"fmt"
	"math"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"kestrel/internal/config"
)

// Decision is the result of a token-bucket admission check.
type Decision struct {
	Allowed         bool
	Limit           int64         // Configured Tokens Per Minute (TPM)
	Burst           int64         // Configured bucket capacity
	Remaining       int64         // Remaining tokens after deduction (clamped >= 0)
	ResetIn         time.Duration // Time until bucket refills to full capacity
	RetryAfter      time.Duration // When !Allowed, time until enough tokens accrue
	EstimatedTokens int64
}

type tenantBucket struct {
	mu           sync.Mutex
	tpm          int64
	burst        int64
	refillPerSec float64
	tokens       float64
	lastRefill   time.Time
	lastSeen     time.Time
}

func newTenantBucket(tpm, burst int64, now time.Time) *tenantBucket {
	if burst <= 0 {
		burst = tpm
	}
	return &tenantBucket{
		tpm:          tpm,
		burst:        burst,
		refillPerSec: float64(tpm) / 60.0,
		tokens:       float64(burst),
		lastRefill:   now,
		lastSeen:     now,
	}
}

func (b *tenantBucket) refillLocked(now time.Time) {
	if now.After(b.lastRefill) {
		elapsed := now.Sub(b.lastRefill).Seconds()
		b.tokens += elapsed * b.refillPerSec
		if b.tokens > float64(b.burst) {
			b.tokens = float64(b.burst)
		}
		b.lastRefill = now
	}
	b.lastSeen = now
}

// Option customizes a Limiter (primarily for deterministic testing).
type Option func(*Limiter)

// WithNowFunc overrides time.Now.
func WithNowFunc(fn func() time.Time) Option {
	return func(l *Limiter) {
		if fn != nil {
			l.now = fn
		}
	}
}

// Limiter implements a per-tenant token-bucket rate limiter tracking Tokens Per
// Minute (TPM) with post-response usage reconciliation.
type Limiter struct {
	cfg config.RateLimitConfig
	now func() time.Time

	mu      sync.RWMutex
	buckets map[string]*tenantBucket

	stopCh    chan struct{}
	closeOnce sync.Once
	wg        sync.WaitGroup
}

// New constructs a Limiter from RateLimitConfig and starts an idle-tenant
// cleanup goroutine if CleanupInterval and TenantTTL are positive.
func New(cfg config.RateLimitConfig, opts ...Option) *Limiter {
	if cfg.DefaultTPM <= 0 {
		cfg.DefaultTPM = 100_000
	}
	if cfg.DefaultBurstTokens <= 0 {
		cfg.DefaultBurstTokens = cfg.DefaultTPM
	}

	l := &Limiter{
		cfg:     cfg,
		now:     time.Now,
		buckets: make(map[string]*tenantBucket),
		stopCh:  make(chan struct{}),
	}
	for _, opt := range opts {
		opt(l)
	}

	if cfg.Enabled && cfg.CleanupInterval > 0 && cfg.TenantTTL > 0 {
		l.wg.Add(1)
		go l.cleanupLoop(cfg.CleanupInterval)
	}
	return l
}

// Close stops the background tenant cleanup goroutine.
func (l *Limiter) Close() {
	l.closeOnce.Do(func() {
		close(l.stopCh)
	})
	l.wg.Wait()
}

// Enabled reports whether rate limiting is active.
func (l *Limiter) Enabled() bool {
	return l.cfg.Enabled
}

// Allow checks if tenantID has at least estimatedTokens available and, if so,
// deducts them atomically from the tenant's token bucket.
func (l *Limiter) Allow(tenantID string, estimatedTokens int64) Decision {
	if !l.cfg.Enabled {
		return Decision{
			Allowed:         true,
			Limit:           l.cfg.DefaultTPM,
			Burst:           l.cfg.DefaultBurstTokens,
			Remaining:       l.cfg.DefaultBurstTokens,
			EstimatedTokens: estimatedTokens,
		}
	}

	if estimatedTokens <= 0 {
		estimatedTokens = 1
	}

	now := l.now()
	b := l.getOrCreateBucket(tenantID, now)

	b.mu.Lock()
	defer b.mu.Unlock()

	b.refillLocked(now)

	cost := float64(estimatedTokens)
	if b.tokens >= cost {
		b.tokens -= cost
		rem := int64(math.Floor(b.tokens))
		if rem < 0 {
			rem = 0
		}
		resetSec := (float64(b.burst) - b.tokens) / b.refillPerSec
		if resetSec < 0 {
			resetSec = 0
		}
		return Decision{
			Allowed:         true,
			Limit:           b.tpm,
			Burst:           b.burst,
			Remaining:       rem,
			ResetIn:         time.Duration(math.Ceil(resetSec * float64(time.Second))),
			EstimatedTokens: estimatedTokens,
		}
	}

	deficit := cost - b.tokens
	retrySec := deficit / b.refillPerSec
	if retrySec < 0 {
		retrySec = 0
	}
	rem := int64(math.Floor(b.tokens))
	if rem < 0 {
		rem = 0
	}
	resetSec := (float64(b.burst) - b.tokens) / b.refillPerSec
	if resetSec < 0 {
		resetSec = 0
	}
	return Decision{
		Allowed:         false,
		Limit:           b.tpm,
		Burst:           b.burst,
		Remaining:       rem,
		ResetIn:         time.Duration(math.Ceil(resetSec * float64(time.Second))),
		RetryAfter:      time.Duration(math.Ceil(retrySec * float64(time.Second))),
		EstimatedTokens: estimatedTokens,
	}
}

// Reconcile adjusts tenantID's bucket after the upstream response reports
// actualTotalTokens:
//   - If actualTotalTokens < estimatedTokens, the unused estimate is refunded (capped at burst).
//   - If actualTotalTokens > estimatedTokens (e.g., generated output tokens), the
//     extra tokens are deducted, allowing temporary negative debt (clamped at -tpm)
//     that subsequent requests pay down via normal refill.
func (l *Limiter) Reconcile(tenantID string, estimatedTokens, actualTotalTokens int64) {
	if !l.cfg.Enabled || actualTotalTokens <= 0 {
		return
	}
	if estimatedTokens <= 0 {
		estimatedTokens = 1
	}
	delta := actualTotalTokens - estimatedTokens
	if delta == 0 {
		return
	}

	now := l.now()
	b := l.getOrCreateBucket(tenantID, now)

	b.mu.Lock()
	b.refillLocked(now)
	b.tokens -= float64(delta)
	if b.tokens > float64(b.burst) {
		b.tokens = float64(b.burst)
	}
	minFloor := -float64(b.tpm)
	if b.tokens < minFloor {
		b.tokens = minFloor
	}
	b.mu.Unlock()
}

func (l *Limiter) getOrCreateBucket(tenantID string, now time.Time) *tenantBucket {
	if tenantID == "" {
		tenantID = "default"
	}

	l.mu.RLock()
	b := l.buckets[tenantID]
	l.mu.RUnlock()
	if b != nil {
		return b
	}

	tpm := l.cfg.DefaultTPM
	burst := l.cfg.DefaultBurstTokens
	if override, ok := l.cfg.Tenants[tenantID]; ok {
		if override.TPM > 0 {
			tpm = override.TPM
		}
		if override.BurstTokens > 0 {
			burst = override.BurstTokens
		} else {
			burst = tpm
		}
	}

	l.mu.Lock()
	if existing := l.buckets[tenantID]; existing != nil {
		l.mu.Unlock()
		return existing
	}
	b = newTenantBucket(tpm, burst, now)
	l.buckets[tenantID] = b
	l.mu.Unlock()
	return b
}

// EvictIdleTenants removes buckets that have not been accessed within TenantTTL.
func (l *Limiter) EvictIdleTenants() int {
	if l.cfg.TenantTTL <= 0 {
		return 0
	}
	cutoff := l.now().Add(-l.cfg.TenantTTL)

	l.mu.Lock()
	defer l.mu.Unlock()

	removed := 0
	for k, b := range l.buckets {
		b.mu.Lock()
		idle := b.lastSeen.Before(cutoff)
		b.mu.Unlock()
		if idle {
			delete(l.buckets, k)
			removed++
		}
	}
	return removed
}

func (l *Limiter) cleanupLoop(interval time.Duration) {
	defer l.wg.Done()
	ticker := time.NewTicker(interval)
	defer ticker.Stop()

	for {
		select {
		case <-l.stopCh:
			return
		case <-ticker.C:
			l.EvictIdleTenants()
		}
	}
}

// ExtractTenantKey extracts the tenant / API key from standard auth headers.
func ExtractTenantKey(r *http.Request) string {
	if auth := strings.TrimSpace(r.Header.Get("Authorization")); auth != "" {
		if len(auth) > 7 && strings.EqualFold(auth[:7], "Bearer ") {
			if key := strings.TrimSpace(auth[7:]); key != "" {
				return key
			}
		}
		return auth
	}
	if key := strings.TrimSpace(r.Header.Get("X-API-Key")); key != "" {
		return key
	}
	return "default"
}

// WriteHeaders sets standard X-RateLimit-* headers (and Retry-After when denied).
func WriteHeaders(h http.Header, d Decision) {
	h.Set("X-RateLimit-Limit-Tokens", strconv.FormatInt(d.Limit, 10))
	h.Set("X-RateLimit-Remaining-Tokens", strconv.FormatInt(d.Remaining, 10))
	resetSecs := int64(math.Ceil(d.ResetIn.Seconds()))
	if resetSecs < 0 {
		resetSecs = 0
	}
	h.Set("X-RateLimit-Reset-Tokens", fmt.Sprintf("%ds", resetSecs))

	if !d.Allowed {
		retrySecs := int64(math.Ceil(d.RetryAfter.Seconds()))
		if retrySecs < 1 {
			retrySecs = 1
		}
		h.Set("Retry-After", strconv.FormatInt(retrySecs, 10))
	}
}

// WriteRateLimitExceeded writes a standard HTTP 429 Too Many Requests response
// with Retry-After and X-RateLimit-* headers.
func WriteRateLimitExceeded(w http.ResponseWriter, d Decision) {
	WriteHeaders(w.Header(), d)
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusTooManyRequests)
	_, _ = w.Write([]byte(`{"error":{"message":"Rate limit exceeded (TPM)","type":"rate_limit_error","code":"rate_limit_exceeded"}}` + "\n"))
}
