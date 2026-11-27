package proxy

import (
	"bytes"
	"context"
	"errors"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httputil"
	"strconv"
	"strings"
	"sync"
	"time"

	"kestrel/internal/config"
	"kestrel/internal/metrics"
	"kestrel/internal/ratelimit"
	"kestrel/internal/router"
)

const (
	HeaderRouterBackend          = "X-Router-Backend"
	HeaderRouterCacheHit         = "X-Router-Cache-Hit"
	HeaderRouterPrefixMatchBytes = "X-Router-Prefix-Match-Bytes"
)

type reqStateKey struct{}

type requestState struct {
	startTime   time.Time
	tenantKey   string
	prompt      []byte
	isStream    bool
	estTokens   int64
	rlDecision  ratelimit.Decision
	decision    *router.Decision
	reconcileMu sync.Once
	errorStatus int
}

// Proxy is a high-concurrency, SSE-aware streaming reverse proxy integrating
// prefix-aware routing, token-bucket TPM rate limiting, circuit breaking, and
// Prometheus observability.
type Proxy struct {
	cfg       config.ProxyConfig
	router    *router.Router
	limiter   *ratelimit.Limiter
	metrics   *metrics.Metrics
	logger    *slog.Logger
	transport *http.Transport
	rp        *httputil.ReverseProxy
}

// New constructs a Proxy with a tuned HTTP transport and a shared
// httputil.ReverseProxy configured with FlushInterval: -1 for zero-buffer SSE.
func New(
	cfg config.ProxyConfig,
	r *router.Router,
	limiter *ratelimit.Limiter,
	m *metrics.Metrics,
	logger *slog.Logger,
) *Proxy {
	if logger == nil {
		logger = slog.Default()
	}
	if cfg.MaxIdleConns <= 0 {
		cfg.MaxIdleConns = 512
	}
	if cfg.MaxIdleConnsPerHost <= 0 {
		cfg.MaxIdleConnsPerHost = 128
	}
	if cfg.IdleConnTimeout <= 0 {
		cfg.IdleConnTimeout = 90 * time.Second
	}
	if cfg.DialTimeout <= 0 {
		cfg.DialTimeout = 5 * time.Second
	}
	if cfg.ResponseHeaderTimeout <= 0 {
		cfg.ResponseHeaderTimeout = 120 * time.Second
	}
	if cfg.MaxBodyBytes <= 0 {
		cfg.MaxBodyBytes = 10 << 20
	}

	dialer := &net.Dialer{
		Timeout:   cfg.DialTimeout,
		KeepAlive: 30 * time.Second,
	}

	transport := &http.Transport{
		Proxy:                 http.ProxyFromEnvironment,
		DialContext:           dialer.DialContext,
		MaxIdleConns:          cfg.MaxIdleConns,
		MaxIdleConnsPerHost:   cfg.MaxIdleConnsPerHost,
		MaxConnsPerHost:       0, // bounded explicitly by backend.MaxInFlight
		IdleConnTimeout:       cfg.IdleConnTimeout,
		TLSHandshakeTimeout:   5 * time.Second,
		ExpectContinueTimeout: 1 * time.Second,
		ResponseHeaderTimeout: cfg.ResponseHeaderTimeout,
		DisableKeepAlives:     false,
	}

	p := &Proxy{
		cfg:       cfg,
		router:    r,
		limiter:   limiter,
		metrics:   m,
		logger:    logger,
		transport: transport,
	}

	p.rp = &httputil.ReverseProxy{
		Transport:     transport,
		FlushInterval: -1, // Immediate flushing for zero-buffered SSE chunks.
		Rewrite: func(pr *httputil.ProxyRequest) {
			st, ok := pr.In.Context().Value(reqStateKey{}).(*requestState)
			if !ok || st == nil || st.decision == nil {
				return
			}
			target := st.decision.Backend.URL
			pr.SetURL(target)
			pr.Out.Host = target.Host
			// Preserve original X-Forwarded-* semantics cleanly.
			pr.SetXForwarded()
		},
		ModifyResponse: p.modifyResponse,
		ErrorHandler:   p.errorHandler,
	}

	return p
}

// CloseIdleConnections releases idle upstream keep-alive connections.
func (p *Proxy) CloseIdleConnections() {
	p.transport.CloseIdleConnections()
}

// Handler returns an http.Handler exposing inference endpoints, /healthz, and
// the Prometheus metricsPath.
func (p *Proxy) Handler(metricsPath string) http.Handler {
	if metricsPath == "" {
		metricsPath = "/metrics"
	}
	mux := http.NewServeMux()
	if p.metrics != nil {
		mux.Handle(metricsPath, p.metrics.Handler())
	}
	mux.HandleFunc("/healthz", p.handleHealthz)
	mux.HandleFunc("/v1/chat/completions", p.handleInference)
	mux.HandleFunc("/v1/completions", p.handleInference)
	// Forward any other /v1/* endpoints (e.g. /v1/models) to a healthy backend.
	mux.HandleFunc("/v1/", p.handlePassthrough)
	return mux
}

func (p *Proxy) handleHealthz(w http.ResponseWriter, r *http.Request) {
	snaps := p.router.Backends()
	healthy := 0
	for _, s := range snaps {
		if s.Healthy {
			healthy++
		}
	}
	w.Header().Set("Content-Type", "application/json")
	if healthy == 0 {
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = w.Write([]byte(`{"status":"unhealthy","healthy_backends":0}` + "\n"))
		return
	}
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte(`{"status":"ok","healthy_backends":` + strconv.Itoa(healthy) + `}` + "\n"))
}

func (p *Proxy) handleInference(w http.ResponseWriter, r *http.Request) {
	startTime := time.Now()

	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}

	rawBody, err := readBodyLimited(r.Body, p.cfg.MaxBodyBytes)
	_ = r.Body.Close()
	if err != nil {
		if errors.Is(err, errBodyTooLarge) {
			writeJSONError(w, http.StatusRequestEntityTooLarge, "request body exceeds max_body_bytes")
			return
		}
		writeJSONError(w, http.StatusBadRequest, "failed to read request body")
		return
	}

	// Restore raw body unmodified for upstream forwarding.
	r.Body = io.NopCloser(bytes.NewReader(rawBody))
	r.ContentLength = int64(len(rawBody))
	r.GetBody = func() (io.ReadCloser, error) {
		return io.NopCloser(bytes.NewReader(rawBody)), nil
	}

	info := router.ExtractRequestInfo(rawBody)
	tenantKey := ratelimit.ExtractTenantKey(r)
	estTokens := ratelimit.EstimateTokens(info.Prompt)

	var rlDec ratelimit.Decision
	if p.limiter != nil {
		rlDec = p.limiter.Allow(tenantKey, estTokens)
		if !rlDec.Allowed {
			p.metrics.IncRateLimitRejected()
			p.metrics.ObserveRequest("none", false, http.StatusTooManyRequests)
			ratelimit.WriteRateLimitExceeded(w, rlDec)
			return
		}
	}

	routeDec, err := p.router.Route(info.Prompt)
	if err != nil {
		status := http.StatusServiceUnavailable
		msg := "no healthy inference backend available"
		if errors.Is(err, router.ErrAllBackendsSaturated) {
			msg = "all inference backends are currently saturated"
		}
		p.metrics.ObserveRequest("none", false, status)
		writeJSONError(w, status, msg)
		return
	}

	backend := routeDec.Backend
	p.metrics.SetBackendInFlight(backend.ID, backend.InFlight())
	p.metrics.ObservePrefixMatchRatio(routeDec.PrefixMatchBytes, routeDec.PromptBytes)

	defer func() {
		routeDec.Release()
		p.metrics.SetBackendInFlight(backend.ID, backend.InFlight())
	}()

	state := &requestState{
		startTime:  startTime,
		tenantKey:  tenantKey,
		prompt:     info.Prompt,
		isStream:   info.Stream,
		estTokens:  estTokens,
		rlDecision: rlDec,
		decision:   routeDec,
	}

	tw := &ttftResponseWriter{
		ResponseWriter: w,
		startTime:      startTime,
		metrics:        p.metrics,
	}

	ctx := context.WithValue(r.Context(), reqStateKey{}, state)
	p.rp.ServeHTTP(tw, r.WithContext(ctx))

	status := tw.statusCode
	if status == 0 {
		if state.errorStatus != 0 {
			status = state.errorStatus
		} else if r.Context().Err() != nil {
			status = 499 // Client Closed Request
		} else {
			status = http.StatusOK
		}
	}
	p.metrics.ObserveRequest(backend.ID, routeDec.CacheHit, status)
}

func (p *Proxy) handlePassthrough(w http.ResponseWriter, r *http.Request) {
	routeDec, err := p.router.Route(nil)
	if err != nil {
		writeJSONError(w, http.StatusServiceUnavailable, "no healthy inference backend available")
		return
	}
	defer routeDec.Release()

	state := &requestState{
		startTime: time.Now(),
		decision:  routeDec,
	}
	ctx := context.WithValue(r.Context(), reqStateKey{}, state)
	p.rp.ServeHTTP(w, r.WithContext(ctx))
}

func (p *Proxy) modifyResponse(resp *http.Response) error {
	st, ok := resp.Request.Context().Value(reqStateKey{}).(*requestState)
	if !ok || st == nil || st.decision == nil {
		return nil
	}

	backendID := st.decision.Backend.ID

	// Inject routing observability headers.
	resp.Header.Set(HeaderRouterBackend, backendID)
	resp.Header.Set(HeaderRouterCacheHit, strconv.FormatBool(st.decision.CacheHit))
	resp.Header.Set(HeaderRouterPrefixMatchBytes, strconv.Itoa(st.decision.PrefixMatchBytes))

	if p.limiter != nil && p.limiter.Enabled() && st.rlDecision.Limit > 0 {
		ratelimit.WriteHeaders(resp.Header, st.rlDecision)
	}

	isSSE := strings.Contains(strings.ToLower(resp.Header.Get("Content-Type")), "text/event-stream")
	if isSSE {
		resp.Header.Set("X-Accel-Buffering", "no")
		if resp.Header.Get("Cache-Control") == "" {
			resp.Header.Set("Cache-Control", "no-cache")
		}
	}

	// Update passive circuit breaker & asynchronously index prefix on response start.
	if resp.StatusCode >= 500 {
		p.router.RecordFailure(backendID)
	} else if resp.StatusCode >= 200 && resp.StatusCode < 300 {
		p.router.RecordSuccess(backendID)
		if len(st.prompt) > 0 {
			p.router.RecordPrefixAsync(st.prompt, backendID)
		}
	}

	// Wrap response body in a zero-buffering pass-through reader to reconcile
	// actual usage.total_tokens once available (JSON body or final SSE chunk).
	if p.limiter != nil && p.limiter.Enabled() && resp.StatusCode >= 200 && resp.StatusCode < 300 && resp.Body != nil {
		resp.Body = newUsageSniffReader(resp.Body, isSSE, func(actualTokens int64) {
			st.reconcileMu.Do(func() {
				p.limiter.Reconcile(st.tenantKey, st.estTokens, actualTokens)
			})
		})
	}

	return nil
}

func (p *Proxy) errorHandler(w http.ResponseWriter, r *http.Request, err error) {
	st, _ := r.Context().Value(reqStateKey{}).(*requestState)

	// Do not penalize upstream backends when the client cancels mid-stream.
	if errors.Is(err, context.Canceled) || errors.Is(r.Context().Err(), context.Canceled) {
		if st != nil {
			st.errorStatus = 499
		}
		return
	}

	if st != nil && st.decision != nil {
		p.router.RecordFailure(st.decision.Backend.ID)
	}

	status := http.StatusBadGateway
	msg := "upstream inference backend error"
	if errors.Is(err, context.DeadlineExceeded) {
		status = http.StatusGatewayTimeout
		msg = "upstream inference backend timed out"
	}

	if st != nil {
		st.errorStatus = status
		w.Header().Set(HeaderRouterBackend, st.decision.Backend.ID)
		w.Header().Set(HeaderRouterCacheHit, strconv.FormatBool(st.decision.CacheHit))
		w.Header().Set(HeaderRouterPrefixMatchBytes, strconv.Itoa(st.decision.PrefixMatchBytes))
	}

	p.logger.Warn("upstream proxy error", "error", err, "status", status)
	writeJSONError(w, status, msg)
}

var errBodyTooLarge = errors.New("request body too large")

func readBodyLimited(r io.Reader, limit int64) ([]byte, error) {
	if r == nil {
		return nil, nil
	}
	data, err := io.ReadAll(io.LimitReader(r, limit+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > limit {
		return nil, errBodyTooLarge
	}
	return data, nil
}

func writeJSONError(w http.ResponseWriter, status int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write([]byte(`{"error":{"message":"` + msg + `"}}` + "\n"))
}

// ttftResponseWriter measures Time-To-First-Token on the first response body
// byte written back to the client while preserving http.Flusher and Unwrap().
type ttftResponseWriter struct {
	http.ResponseWriter
	startTime    time.Time
	metrics      *metrics.Metrics
	statusCode   int
	recordedTTFT bool
}

func (w *ttftResponseWriter) WriteHeader(code int) {
	if w.statusCode == 0 {
		w.statusCode = code
	}
	w.ResponseWriter.WriteHeader(code)
}

func (w *ttftResponseWriter) Write(b []byte) (int, error) {
	if w.statusCode == 0 {
		w.statusCode = http.StatusOK
	}
	if !w.recordedTTFT && len(b) > 0 {
		w.recordedTTFT = true
		if w.metrics != nil {
			w.metrics.ObserveTTFT(time.Since(w.startTime))
		}
	}
	return w.ResponseWriter.Write(b)
}

func (w *ttftResponseWriter) Flush() {
	if f, ok := w.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

func (w *ttftResponseWriter) Unwrap() http.ResponseWriter {
	return w.ResponseWriter
}

// usageSniffReader wraps an upstream response body without buffering or
// delaying reads, opportunistically extracting usage.total_tokens from either
// a JSON body or SSE data frames.
type usageSniffReader struct {
	rc      io.ReadCloser
	isSSE   bool
	onUsage func(int64)
	found   bool

	// SSE line fragment carry-over across TCP reads (capped at 64 KiB).
	lineBuf []byte
	// Non-SSE JSON capture buffer (capped at 512 KiB).
	jsonBuf bytes.Buffer
}

const (
	maxSSELineCapture  = 64 << 10
	maxJSONBodyCapture = 512 << 10
)

func newUsageSniffReader(rc io.ReadCloser, isSSE bool, onUsage func(int64)) *usageSniffReader {
	return &usageSniffReader{
		rc:      rc,
		isSSE:   isSSE,
		onUsage: onUsage,
	}
}

func (u *usageSniffReader) Read(p []byte) (int, error) {
	n, err := u.rc.Read(p)
	if n > 0 && !u.found {
		if u.isSSE {
			u.inspectSSE(p[:n])
		} else if u.jsonBuf.Len() < maxJSONBodyCapture {
			rem := maxJSONBodyCapture - u.jsonBuf.Len()
			chunk := p[:n]
			if len(chunk) > rem {
				chunk = chunk[:rem]
			}
			u.jsonBuf.Write(chunk)
		}
	}
	if err == io.EOF {
		u.finalize()
	}
	return n, err
}

func (u *usageSniffReader) Close() error {
	u.finalize()
	return u.rc.Close()
}

func (u *usageSniffReader) inspectSSE(chunk []byte) {
	for len(chunk) > 0 && !u.found {
		nl := bytes.IndexByte(chunk, '\n')
		if nl == -1 {
			if len(u.lineBuf)+len(chunk) <= maxSSELineCapture {
				u.lineBuf = append(u.lineBuf, chunk...)
			} else {
				u.lineBuf = u.lineBuf[:0]
			}
			return
		}

		var line []byte
		if len(u.lineBuf) > 0 {
			if len(u.lineBuf)+nl <= maxSSELineCapture {
				u.lineBuf = append(u.lineBuf, chunk[:nl]...)
				line = u.lineBuf
			}
			u.lineBuf = u.lineBuf[:0]
		} else {
			line = chunk[:nl]
		}
		chunk = chunk[nl+1:]

		u.tryParseSSELine(line)
	}
}

func (u *usageSniffReader) tryParseSSELine(line []byte) {
	line = bytes.TrimSpace(line)
	if !bytes.HasPrefix(line, []byte("data:")) {
		return
	}
	payload := bytes.TrimSpace(line[5:])
	if len(payload) == 0 || bytes.Equal(payload, []byte("[DONE]")) {
		return
	}
	if total, ok := ratelimit.ExtractUsageTotalTokens(payload); ok {
		u.found = true
		u.onUsage(total)
	}
}

func (u *usageSniffReader) finalize() {
	if u.found {
		return
	}
	if u.isSSE {
		if len(u.lineBuf) > 0 {
			u.tryParseSSELine(u.lineBuf)
			u.lineBuf = u.lineBuf[:0]
		}
		return
	}
	if u.jsonBuf.Len() > 0 {
		if total, ok := ratelimit.ExtractUsageTotalTokens(u.jsonBuf.Bytes()); ok {
			u.found = true
			u.onUsage(total)
		}
	}
}
