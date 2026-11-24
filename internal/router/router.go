package router

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"kestrel/internal/config"
	"kestrel/internal/radix"
)

var (
	// ErrNoHealthyBackend indicates all configured backends are unhealthy or circuit-broken.
	ErrNoHealthyBackend = errors.New("no healthy inference backend available")
	// ErrAllBackendsSaturated indicates healthy backends exist but all reached MaxInFlight.
	ErrAllBackendsSaturated = errors.New("all healthy inference backends are at max in-flight saturation")
)

// Decision describes the backend selected for an incoming inference request.
type Decision struct {
	Backend          *Backend
	CacheHit         bool
	PrefixMatchBytes int
	PromptBytes      int
	releaseOnce      sync.Once
	releaseFn        func()
}

// Release frees the in-flight slot acquired for this request. Safe to call multiple times.
func (d *Decision) Release() {
	if d == nil || d.releaseFn == nil {
		return
	}
	d.releaseOnce.Do(d.releaseFn)
}

type prefixUpdate struct {
	prompt    []byte
	backendID string
}

// Option customizes a Router (primarily for deterministic testing).
type Option func(*Router)

// WithNowFunc overrides time.Now for circuit-breaker and health timestamps.
func WithNowFunc(fn func() time.Time) Option {
	return func(r *Router) {
		if fn != nil {
			r.now = fn
		}
	}
}

// WithHTTPClient overrides the HTTP client used for periodic /health probes.
func WithHTTPClient(c *http.Client) Option {
	return func(r *Router) {
		if c != nil {
			r.healthClient = c
		}
	}
}

// WithDisableHealthCheck disables the background /health polling loop.
func WithDisableHealthCheck() Option {
	return func(r *Router) {
		r.disableHealthLoop = true
	}
}

// Router combines a prefix Radix Tree, Consistent Hash Ring with Bounded Loads,
// periodic active health probing, and passive circuit breaking.
type Router struct {
	cfg      config.RoutingConfig
	backends []*Backend
	byID     map[string]*Backend
	ring     *HashRing
	tree     *radix.Tree

	rrCounter atomic.Uint64
	now       func() time.Time

	healthClient      *http.Client
	disableHealthLoop bool

	updateCh  chan prefixUpdate
	stopCh    chan struct{}
	closeOnce sync.Once
	wg        sync.WaitGroup
}

// New creates a Router backed by the given backend configs, routing policy, and
// Radix Tree prefix index.
func New(backendsCfg []config.BackendConfig, routingCfg config.RoutingConfig, tree *radix.Tree, opts ...Option) (*Router, error) {
	if len(backendsCfg) == 0 {
		return nil, errors.New("router requires at least one backend")
	}

	backends := make([]*Backend, 0, len(backendsCfg))
	byID := make(map[string]*Backend, len(backendsCfg))
	ringNodes := make([]RingNode, 0, len(backendsCfg))

	for _, bc := range backendsCfg {
		u, err := url.Parse(bc.URL)
		if err != nil || u.Scheme == "" || u.Host == "" {
			return nil, fmt.Errorf("invalid backend url %q for %q", bc.URL, bc.ID)
		}
		maxIF := int64(bc.MaxInFlight)
		if maxIF <= 0 {
			maxIF = int64(routingCfg.MaxInFlightPerBackend)
		}
		b := NewBackend(bc.ID, u, bc.Weight, maxIF)
		backends = append(backends, b)
		byID[b.ID] = b
		ringNodes = append(ringNodes, RingNode{ID: b.ID, Weight: b.Weight})
	}

	if routingCfg.Mode == "" {
		routingCfg.Mode = "prefix"
	}
	if routingCfg.HashPrefixBytes <= 0 {
		routingCfg.HashPrefixBytes = 256
	}
	if routingCfg.CircuitBreakerFailures <= 0 {
		routingCfg.CircuitBreakerFailures = 3
	}
	if routingCfg.CircuitBreakerCooldown <= 0 {
		routingCfg.CircuitBreakerCooldown = 15 * time.Second
	}
	if routingCfg.HealthCheckPath == "" {
		routingCfg.HealthCheckPath = "/health"
	}

	hcTimeout := routingCfg.HealthCheckTimeout
	if hcTimeout <= 0 {
		hcTimeout = 2 * time.Second
	}

	r := &Router{
		cfg:      routingCfg,
		backends: backends,
		byID:     byID,
		ring:     NewHashRing(routingCfg.ConsistentHashReplicas, routingCfg.BoundedLoadFactor, ringNodes),
		tree:     tree,
		now:      time.Now,
		healthClient: &http.Client{
			Timeout: hcTimeout,
		},
		updateCh: make(chan prefixUpdate, 4096),
		stopCh:   make(chan struct{}),
	}

	for _, opt := range opts {
		opt(r)
	}

	if r.tree != nil {
		r.wg.Add(1)
		go r.prefixUpdateLoop()
	}

	if !r.disableHealthLoop && routingCfg.HealthCheckInterval > 0 {
		r.wg.Add(1)
		go r.healthCheckLoop(routingCfg.HealthCheckInterval)
	}

	return r, nil
}

// Close stops background health checks and drains queued async radix-tree updates.
func (r *Router) Close() {
	r.closeOnce.Do(func() {
		close(r.stopCh)
	})
	r.wg.Wait()
}

// Route selects a healthy, unsaturated backend for prompt and atomically
// acquires an in-flight slot on it. Callers MUST invoke decision.Release() once
// the upstream request finishes.
func (r *Router) Route(prompt []byte) (*Decision, error) {
	if r.cfg.Mode == "round_robin" {
		return r.routeRoundRobin(prompt)
	}
	return r.routePrefixAware(prompt)
}

func (r *Router) routePrefixAware(prompt []byte) (*Decision, error) {
	now := r.now()
	estKV := int64(len(prompt))

	var matchedBytes int
	if r.tree != nil && len(prompt) > 0 {
		candidateID, matchLen := r.tree.LongestPrefixMatchFilter(prompt, func(id string) bool {
			b, ok := r.byID[id]
			if !ok {
				return false
			}
			return b.IsHealthy(now) && b.InFlight() < b.MaxInFlight
		})
		matchedBytes = matchLen

		if candidateID != "" && matchLen >= r.cfg.MinPrefixMatchBytes {
			if b, ok := r.byID[candidateID]; ok && b.IsHealthy(now) && b.Acquire(estKV) {
				return r.newDecision(b, true, matchLen, len(prompt), estKV), nil
			}
		}
	}

	// Cache Miss (or matched backend saturated/unhealthy): fall back to
	// Consistent Hashing with Bounded Loads over the first N prompt bytes.
	hashKey := prompt
	if len(hashKey) > r.cfg.HashPrefixBytes {
		hashKey = hashKey[:r.cfg.HashPrefixBytes]
	}

	// Retry up to len(backends) times in case another goroutine acquires the
	// last slot on the chosen backend between Pick and Acquire.
	for attempt := 0; attempt < len(r.backends); attempt++ {
		id, err := r.ring.Pick(hashKey, func(nodeID string) NodeState {
			b := r.byID[nodeID]
			return NodeState{
				Healthy:     b.IsHealthy(now),
				Load:        b.InFlight(),
				MaxInFlight: b.MaxInFlight,
			}
		})
		if err != nil {
			return nil, err
		}
		b := r.byID[id]
		if b.Acquire(estKV) {
			return r.newDecision(b, false, matchedBytes, len(prompt), estKV), nil
		}
	}

	return nil, ErrAllBackendsSaturated
}

func (r *Router) routeRoundRobin(prompt []byte) (*Decision, error) {
	now := r.now()
	estKV := int64(len(prompt))
	n := len(r.backends)
	start := int((r.rrCounter.Add(1) - 1) % uint64(n))

	sawHealthy := false
	for i := 0; i < n; i++ {
		b := r.backends[(start+i)%n]
		if !b.IsHealthy(now) {
			continue
		}
		sawHealthy = true
		if b.Acquire(estKV) {
			return r.newDecision(b, false, 0, len(prompt), estKV), nil
		}
	}

	if !sawHealthy {
		return nil, ErrNoHealthyBackend
	}
	return nil, ErrAllBackendsSaturated
}

func (r *Router) newDecision(b *Backend, hit bool, matchBytes, promptBytes int, estKV int64) *Decision {
	return &Decision{
		Backend:          b,
		CacheHit:         hit,
		PrefixMatchBytes: matchBytes,
		PromptBytes:      promptBytes,
		releaseFn: func() {
			b.Release(estKV)
		},
	}
}

// RecordPrefixAsync schedules an asynchronous Radix Tree update for prompt on
// backendID (typically invoked on response start).
func (r *Router) RecordPrefixAsync(prompt []byte, backendID string) {
	if r.tree == nil || len(prompt) == 0 || backendID == "" {
		return
	}
	// Copy prompt bytes so caller buffers can be reused/GC'd safely.
	cp := make([]byte, len(prompt))
	copy(cp, prompt)

	select {
	case r.updateCh <- prefixUpdate{prompt: cp, backendID: backendID}:
	default:
		// Drop under extreme backpressure rather than stalling the proxy hot path.
	}
}

func (r *Router) prefixUpdateLoop() {
	defer r.wg.Done()
	for {
		select {
		case u := <-r.updateCh:
			r.tree.Insert(u.prompt, u.backendID)
		case <-r.stopCh:
			// Drain remaining queued updates before exiting.
			for {
				select {
				case u := <-r.updateCh:
					r.tree.Insert(u.prompt, u.backendID)
				default:
					return
				}
			}
		}
	}
}

// RecordSuccess notifies the passive circuit breaker that backendID succeeded.
func (r *Router) RecordSuccess(backendID string) {
	if b, ok := r.byID[backendID]; ok {
		b.RecordSuccess()
	}
}

// RecordFailure notifies the passive circuit breaker of a 5xx or transport/timeout
// error on backendID.
func (r *Router) RecordFailure(backendID string) (tripped bool) {
	if b, ok := r.byID[backendID]; ok {
		return b.RecordFailure(r.now(), r.cfg.CircuitBreakerFailures, r.cfg.CircuitBreakerCooldown)
	}
	return false
}

// Backends returns point-in-time snapshots of all backends.
func (r *Router) Backends() []BackendSnapshot {
	now := r.now()
	out := make([]BackendSnapshot, len(r.backends))
	for i, b := range r.backends {
		out[i] = b.Snapshot(now)
	}
	return out
}

// CheckHealthNow runs one synchronous health check pass across all backends.
func (r *Router) CheckHealthNow(ctx context.Context) {
	var wg sync.WaitGroup
	for _, b := range r.backends {
		wg.Add(1)
		go func(backend *Backend) {
			defer wg.Done()
			ok := r.probeBackend(ctx, backend)
			backend.SetHealthProbe(ok)
		}(b)
	}
	wg.Wait()
}

func (r *Router) healthCheckLoop(interval time.Duration) {
	defer r.wg.Done()
	ticker := time.NewTicker(interval)
	defer ticker.Stop()

	for {
		select {
		case <-r.stopCh:
			return
		case <-ticker.C:
			ctx, cancel := context.WithTimeout(context.Background(), r.healthClient.Timeout)
			r.CheckHealthNow(ctx)
			cancel()
		}
	}
}

func (r *Router) probeBackend(ctx context.Context, b *Backend) bool {
	base := strings.TrimRight(b.URL.String(), "/")
	path := r.cfg.HealthCheckPath
	if !strings.HasPrefix(path, "/") {
		path = "/" + path
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, base+path, nil)
	if err != nil {
		return false
	}
	resp, err := r.healthClient.Do(req)
	if err != nil {
		return false
	}
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
	_ = resp.Body.Close()
	return resp.StatusCode >= 200 && resp.StatusCode < 300
}
