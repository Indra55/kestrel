package mockvllm

import (
	"container/list"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/cespare/xxhash/v2"

	"kestrel/internal/ratelimit"
	"kestrel/internal/router"
)

const (
	HeaderMockBackendID   = "X-Mock-Backend-ID"
	HeaderMockKVHit       = "X-Mock-KV-Hit"
	HeaderMockCachedBytes = "X-Mock-Cached-Bytes"
)

// Config controls the simulated KV-cache and prefill/decode latency of a mock-vllm node.
type Config struct {
	ID              string
	BlockSize       int           // KV-cache block size in bytes (default 64)
	MaxCacheBlocks  int           // Local LRU capacity in blocks (default 8192)
	HitBaseLatency  time.Duration // Base TTFT when prefix hits local KV cache (default 20ms)
	MissBaseLatency time.Duration // Base TTFT on KV-cache miss (default 300ms)
	UncachedPerKB   time.Duration // Extra prefill latency per KiB of uncached prompt (default 40ms)
	MinHitRatio     float64       // Minimum fraction of prompt cached to qualify as a fast KV hit (default 0.30)
	OutputTokens    int           // Simulated generated tokens per request (default 12)
	InterTokenDelay time.Duration // Delay between streamed SSE chunks (default 5ms)
}

// Server simulates an OpenAI-compatible vLLM backend with a local LRU KV-cache.
type Server struct {
	cfg     Config
	cache   *kvBlockLRU
	healthy atomic.Bool
	reqSeq  atomic.Uint64
}

// New creates a new mock-vllm Server.
func New(cfg Config) *Server {
	if cfg.ID == "" {
		cfg.ID = "mock-vllm-1"
	}
	if cfg.BlockSize <= 0 {
		cfg.BlockSize = 64
	}
	if cfg.MaxCacheBlocks <= 0 {
		cfg.MaxCacheBlocks = 8192
	}
	if cfg.HitBaseLatency <= 0 {
		cfg.HitBaseLatency = 20 * time.Millisecond
	}
	if cfg.MissBaseLatency <= 0 {
		cfg.MissBaseLatency = 300 * time.Millisecond
	}
	if cfg.UncachedPerKB <= 0 {
		cfg.UncachedPerKB = 40 * time.Millisecond
	}
	if cfg.MinHitRatio <= 0 {
		cfg.MinHitRatio = 0.30
	}
	if cfg.OutputTokens <= 0 {
		cfg.OutputTokens = 12
	}
	if cfg.InterTokenDelay < 0 {
		cfg.InterTokenDelay = 0
	}

	s := &Server{
		cfg:   cfg,
		cache: newKVBlockLRU(cfg.MaxCacheBlocks),
	}
	s.healthy.Store(true)
	return s
}

// SetHealthy toggles the /health endpoint response (200 vs 503).
func (s *Server) SetHealthy(ok bool) {
	s.healthy.Store(ok)
}

// Handler returns the HTTP handler for this mock-vllm instance.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/health", s.handleHealth)
	mux.HandleFunc("/v1/models", s.handleModels)
	mux.HandleFunc("/v1/chat/completions", s.handleInference)
	mux.HandleFunc("/v1/completions", s.handleInference)
	return mux
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	if !s.healthy.Load() {
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = w.Write([]byte(`{"status":"unhealthy"}` + "\n"))
		return
	}
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte(`{"status":"ok"}` + "\n"))
}

func (s *Server) handleModels(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"mock-llama-3-8b","object":"model"}]}` + "\n"))
}

var sampleTokens = []string{
	"Prefix", "-aware", " KV", "-cache", " routing", " keeps",
	" shared", " prompt", " blocks", " warm", " on", " GPU",
	" memory", " to", " dramatically", " reduce", " TTFT", ".",
}

func (s *Server) handleInference(w http.ResponseWriter, r *http.Request) {
	if !s.healthy.Load() {
		http.Error(w, `{"error":{"message":"backend unhealthy"}}`, http.StatusServiceUnavailable)
		return
	}

	rawBody, err := io.ReadAll(io.LimitReader(r.Body, 10<<20))
	_ = r.Body.Close()
	if err != nil {
		http.Error(w, `{"error":{"message":"invalid body"}}`, http.StatusBadRequest)
		return
	}

	info := router.ExtractRequestInfo(rawBody)
	model := info.Model
	if model == "" {
		model = "mock-llama-3-8b"
	}
	outTokens := s.cfg.OutputTokens
	if info.MaxTokens > 0 && info.MaxTokens < outTokens {
		outTokens = info.MaxTokens
	}

	// Evaluate prefix-chained KV-cache match against local LRU and insert all blocks.
	cachedBytes := s.cache.MatchAndInsert(info.Prompt, s.cfg.BlockSize)
	uncachedBytes := len(info.Prompt) - cachedBytes
	if uncachedBytes < 0 {
		uncachedBytes = 0
	}

	isKVHit := len(info.Prompt) > 0 && cachedBytes >= s.cfg.BlockSize &&
		(float64(cachedBytes)/float64(len(info.Prompt)) >= s.cfg.MinHitRatio || cachedBytes >= 2*s.cfg.BlockSize)

	extraPrefill := time.Duration(float64(uncachedBytes)/1024.0*float64(s.cfg.UncachedPerKB))
	var prefillLatency time.Duration
	if isKVHit {
		// Cache hit: fast base TTFT + proportional prefill only for uncached suffix.
		prefillLatency = s.cfg.HitBaseLatency + extraPrefill/2
	} else {
		// Cache miss: slow base TTFT + full uncached prefill cost.
		prefillLatency = s.cfg.MissBaseLatency + extraPrefill
	}

	// Simulate prefill latency while honoring client cancellation.
	if prefillLatency > 0 {
		timer := time.NewTimer(prefillLatency)
		select {
		case <-timer.C:
		case <-r.Context().Done():
			timer.Stop()
			return
		}
	}

	promptTokens := ratelimit.EstimateTokens(info.Prompt)
	totalTokens := promptTokens + int64(outTokens)
	reqID := fmt.Sprintf("chatcmpl-%s-%d", s.cfg.ID, s.reqSeq.Add(1))

	w.Header().Set(HeaderMockBackendID, s.cfg.ID)
	w.Header().Set(HeaderMockKVHit, strconv.FormatBool(isKVHit))
	w.Header().Set(HeaderMockCachedBytes, strconv.Itoa(cachedBytes))

	if info.Stream {
		s.writeSSEStream(w, r, reqID, model, outTokens, promptTokens, totalTokens)
		return
	}
	s.writeJSONResponse(w, reqID, model, outTokens, promptTokens, totalTokens)
}

func (s *Server) writeSSEStream(
	w http.ResponseWriter,
	r *http.Request,
	reqID, model string,
	outTokens int,
	promptTokens, totalTokens int64,
) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)

	flusher, canFlush := w.(http.Flusher)

	for i := 0; i < outTokens; i++ {
		if i > 0 && s.cfg.InterTokenDelay > 0 {
			timer := time.NewTimer(s.cfg.InterTokenDelay)
			select {
			case <-timer.C:
			case <-r.Context().Done():
				timer.Stop()
				return
			}
		} else if r.Context().Err() != nil {
			return
		}

		tok := sampleTokens[i%len(sampleTokens)]
		chunk := map[string]any{
			"id":      reqID,
			"object":  "chat.completion.chunk",
			"created": time.Now().Unix(),
			"model":   model,
			"choices": []map[string]any{
				{
					"index": 0,
					"delta": map[string]string{
						"content": tok,
					},
					"finish_reason": nil,
				},
			},
		}
		raw, _ := json.Marshal(chunk)
		if _, err := fmt.Fprintf(w, "data: %s\n\n", raw); err != nil {
			return
		}
		if canFlush {
			flusher.Flush()
		}
	}

	// Final usage chunk (OpenAI stream_options: include_usage format).
	finalChunk := map[string]any{
		"id":      reqID,
		"object":  "chat.completion.chunk",
		"created": time.Now().Unix(),
		"model":   model,
		"choices": []map[string]any{
			{
				"index":         0,
				"delta":         map[string]string{},
				"finish_reason": "stop",
			},
		},
		"usage": map[string]int64{
			"prompt_tokens":     promptTokens,
			"completion_tokens": int64(outTokens),
			"total_tokens":      totalTokens,
		},
	}
	rawFinal, _ := json.Marshal(finalChunk)
	_, _ = fmt.Fprintf(w, "data: %s\n\n", rawFinal)
	_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	if canFlush {
		flusher.Flush()
	}
}

func (s *Server) writeJSONResponse(
	w http.ResponseWriter,
	reqID, model string,
	outTokens int,
	promptTokens, totalTokens int64,
) {
	content := ""
	for i := 0; i < outTokens; i++ {
		content += sampleTokens[i%len(sampleTokens)]
	}
	resp := map[string]any{
		"id":      reqID,
		"object":  "chat.completion",
		"created": time.Now().Unix(),
		"model":   model,
		"choices": []map[string]any{
			{
				"index": 0,
				"message": map[string]string{
					"role":    "assistant",
					"content": content,
				},
				"finish_reason": "stop",
			},
		},
		"usage": map[string]int64{
			"prompt_tokens":     promptTokens,
			"completion_tokens": int64(outTokens),
			"total_tokens":      totalTokens,
		},
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_ = json.NewEncoder(w).Encode(resp)
}

// kvBlockLRU models a backend's local paged KV-cache using prefix-chained
// block hashes with LRU eviction.
type kvBlockLRU struct {
	mu      sync.Mutex
	maxSize int
	ll      *list.List
	items   map[uint64]*list.Element
}

func newKVBlockLRU(maxBlocks int) *kvBlockLRU {
	return &kvBlockLRU{
		maxSize: maxBlocks,
		ll:      list.New(),
		items:   make(map[uint64]*list.Element, min(maxBlocks, 1024)),
	}
}

// MatchAndInsert computes prefix-chained block hashes for prompt, measures the
// contiguous cached prefix length from block 0, and inserts/touches all blocks
// in the local LRU cache.
func (c *kvBlockLRU) MatchAndInsert(prompt []byte, blockSize int) (matchedBytes int) {
	numBlocks := len(prompt) / blockSize
	if numBlocks == 0 {
		return 0
	}

	hashes := make([]uint64, numBlocks)
	var prev uint64
	var seedBuf [8]byte
	for i := 0; i < numBlocks; i++ {
		off := i * blockSize
		d := xxhash.New()
		binary.LittleEndian.PutUint64(seedBuf[:], prev)
		_, _ = d.Write(seedBuf[:])
		_, _ = d.Write(prompt[off : off+blockSize])
		prev = d.Sum64()
		hashes[i] = prev
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	// Measure contiguous prefix hit starting from block 0.
	matchedBlocks := 0
	for i, h := range hashes {
		if elem, ok := c.items[h]; ok && i == matchedBlocks {
			matchedBlocks++
			c.ll.MoveToFront(elem)
		} else {
			break
		}
	}

	// Insert/touch remaining blocks in LRU order.
	for i := matchedBlocks; i < len(hashes); i++ {
		h := hashes[i]
		if elem, ok := c.items[h]; ok {
			c.ll.MoveToFront(elem)
			continue
		}
		elem := c.ll.PushFront(h)
		c.items[h] = elem
		if c.ll.Len() > c.maxSize {
			oldest := c.ll.Back()
			if oldest != nil {
				c.ll.Remove(oldest)
				delete(c.items, oldest.Value.(uint64))
			}
		}
	}

	return matchedBlocks * blockSize
}
