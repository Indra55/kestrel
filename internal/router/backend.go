package router

import (
	"net/url"
	"sync"
	"sync/atomic"
	"time"
)

// Backend represents a single upstream inference server and tracks its live
// concurrency, estimated active KV-cache load, and health/circuit-breaker state.
type Backend struct {
	ID          string
	URL         *url.URL
	Weight      int
	MaxInFlight int64

	inFlight      atomic.Int64
	activeKVBytes atomic.Int64

	mu                  sync.RWMutex
	healthProbeOK       bool
	consecutiveFailures int
	circuitOpenUntil    time.Time
}

// NewBackend creates a healthy Backend instance.
func NewBackend(id string, target *url.URL, weight int, maxInFlight int64) *Backend {
	if weight <= 0 {
		weight = 1
	}
	if maxInFlight <= 0 {
		maxInFlight = 64
	}
	return &Backend{
		ID:            id,
		URL:           target,
		Weight:        weight,
		MaxInFlight:   maxInFlight,
		healthProbeOK: true,
	}
}

// InFlight returns the current number of active in-flight requests.
func (b *Backend) InFlight() int64 {
	return b.inFlight.Load()
}

// ActiveKVBytes returns the estimated bytes of prompt context currently in flight.
func (b *Backend) ActiveKVBytes() int64 {
	return b.activeKVBytes.Load()
}

// IsHealthy reports whether the backend passed active health checks and its
// passive circuit breaker is either closed or past its cooldown (half-open).
func (b *Backend) IsHealthy(now time.Time) bool {
	b.mu.RLock()
	defer b.mu.RUnlock()
	if !b.healthProbeOK {
		return false
	}
	if !b.circuitOpenUntil.IsZero() && now.Before(b.circuitOpenUntil) {
		return false
	}
	return true
}

// Acquire atomically reserves one in-flight slot if below MaxInFlight.
func (b *Backend) Acquire(estKVBytes int64) bool {
	for {
		cur := b.inFlight.Load()
		if cur >= b.MaxInFlight {
			return false
		}
		if b.inFlight.CompareAndSwap(cur, cur+1) {
			if estKVBytes > 0 {
				b.activeKVBytes.Add(estKVBytes)
			}
			return true
		}
	}
}

// Release frees one in-flight slot and subtracts estKVBytes from active KV load.
func (b *Backend) Release(estKVBytes int64) {
	if b.inFlight.Add(-1) < 0 {
		b.inFlight.Store(0)
	}
	if estKVBytes > 0 {
		if b.activeKVBytes.Add(-estKVBytes) < 0 {
			b.activeKVBytes.Store(0)
		}
	}
}

// RecordSuccess resets passive circuit-breaker failure streaks.
func (b *Backend) RecordSuccess() {
	b.mu.Lock()
	b.consecutiveFailures = 0
	b.circuitOpenUntil = time.Time{}
	b.healthProbeOK = true
	b.mu.Unlock()
}

// RecordFailure increments consecutive 5xx/timeout failures and opens the
// passive circuit breaker once threshold is reached.
func (b *Backend) RecordFailure(now time.Time, threshold int, cooldown time.Duration) (tripped bool) {
	if threshold <= 0 {
		threshold = 3
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	b.consecutiveFailures++
	if b.consecutiveFailures >= threshold {
		b.circuitOpenUntil = now.Add(cooldown)
		return true
	}
	return false
}

// SetHealthProbe updates the active /health probe status. A successful probe
// also closes an open passive circuit breaker so recovery is immediate.
func (b *Backend) SetHealthProbe(ok bool) {
	b.mu.Lock()
	b.healthProbeOK = ok
	if ok {
		b.consecutiveFailures = 0
		b.circuitOpenUntil = time.Time{}
	}
	b.mu.Unlock()
}

// BackendSnapshot is a read-only view of backend state for metrics/diagnostics.
type BackendSnapshot struct {
	ID            string
	URL           string
	Healthy       bool
	InFlight      int64
	MaxInFlight   int64
	ActiveKVBytes int64
}

// Snapshot returns a point-in-time summary of the backend's state.
func (b *Backend) Snapshot(now time.Time) BackendSnapshot {
	return BackendSnapshot{
		ID:            b.ID,
		URL:           b.URL.String(),
		Healthy:       b.IsHealthy(now),
		InFlight:      b.InFlight(),
		MaxInFlight:   b.MaxInFlight,
		ActiveKVBytes: b.ActiveKVBytes(),
	}
}
