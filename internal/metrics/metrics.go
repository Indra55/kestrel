package metrics

import (
	"net/http"
	"strconv"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promhttp"
)

// Metrics owns the Prometheus registry and all kestrel instrumentation.
type Metrics struct {
	registry *prometheus.Registry

	RequestsTotal     *prometheus.CounterVec
	TTFTSeconds       prometheus.Histogram
	PrefixMatchRatio  prometheus.Histogram
	BackendInFlight   *prometheus.GaugeVec
	RateLimitRejected prometheus.Counter
}

// New creates a new Metrics collection backed by an isolated Prometheus registry.
func New() *Metrics {
	reg := prometheus.NewRegistry()

	m := &Metrics{
		registry: reg,
		RequestsTotal: prometheus.NewCounterVec(
			prometheus.CounterOpts{
				Name: "kestrel_requests_total",
				Help: "Total number of inference requests handled by kestrel.",
			},
			[]string{"backend", "cache_hit", "status"},
		),
		TTFTSeconds: prometheus.NewHistogram(
			prometheus.HistogramOpts{
				Name:    "kestrel_ttft_seconds",
				Help:    "Time-To-First-Token (seconds from request receipt to first response byte written).",
				Buckets: []float64{0.005, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 2.0, 5.0, 10.0},
			},
		),
		PrefixMatchRatio: prometheus.NewHistogram(
			prometheus.HistogramOpts{
				Name:    "kestrel_prefix_match_ratio",
				Help:    "Ratio of matched KV-cache prefix bytes to total prompt bytes.",
				Buckets: []float64{0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0},
			},
		),
		BackendInFlight: prometheus.NewGaugeVec(
			prometheus.GaugeOpts{
				Name: "kestrel_backend_inflight",
				Help: "Current number of active in-flight requests per inference backend.",
			},
			[]string{"backend"},
		),
		RateLimitRejected: prometheus.NewCounter(
			prometheus.CounterOpts{
				Name: "kestrel_ratelimit_rejected_total",
				Help: "Total number of requests rejected by the token-aware rate limiter (HTTP 429).",
			},
		),
	}

	reg.MustRegister(
		m.RequestsTotal,
		m.TTFTSeconds,
		m.PrefixMatchRatio,
		m.BackendInFlight,
		m.RateLimitRejected,
	)
	return m
}

// Handler returns an http.Handler serving metrics in Prometheus exposition format.
func (m *Metrics) Handler() http.Handler {
	return promhttp.HandlerFor(m.registry, promhttp.HandlerOpts{})
}

// ObserveRequest records completion of an inference request.
func (m *Metrics) ObserveRequest(backendID string, cacheHit bool, statusCode int) {
	if m == nil {
		return
	}
	m.RequestsTotal.WithLabelValues(
		backendID,
		strconv.FormatBool(cacheHit),
		strconv.Itoa(statusCode),
	).Inc()
}

// ObserveTTFT records the Time-To-First-Token duration.
func (m *Metrics) ObserveTTFT(d time.Duration) {
	if m == nil {
		return
	}
	m.TTFTSeconds.Observe(d.Seconds())
}

// ObservePrefixMatchRatio records matchedBytes / promptBytes clamped to [0, 1].
func (m *Metrics) ObservePrefixMatchRatio(matchBytes, promptBytes int) {
	if m == nil || promptBytes <= 0 {
		return
	}
	ratio := float64(matchBytes) / float64(promptBytes)
	if ratio < 0 {
		ratio = 0
	}
	if ratio > 1 {
		ratio = 1
	}
	m.PrefixMatchRatio.Observe(ratio)
}

// SetBackendInFlight sets the current active in-flight gauge for backendID.
func (m *Metrics) SetBackendInFlight(backendID string, inflight int64) {
	if m == nil {
		return
	}
	m.BackendInFlight.WithLabelValues(backendID).Set(float64(inflight))
}

// IncRateLimitRejected increments the 429 rejection counter.
func (m *Metrics) IncRateLimitRejected() {
	if m == nil {
		return
	}
	m.RateLimitRejected.Inc()
}
