# Kestrel — Prefix-Aware LLM Inference Router

High-throughput, OpenAI-compatible reverse proxy in Go for multi-node LLM inference (`vLLM`, `SGLang`, `llama.cpp`). Routes `/v1/chat/completions` and `/v1/completions` requests to the backend holding the longest warm KV-cache prefix—slashing Time-To-First-Token (TTFT) while enforcing per-tenant TPM rate limits and bounded backend load.

---

## Architecture & Request Flow

```mermaid
flowchart LR
    C["Client (OpenAI API / SSE)"] --> P["Ingress & Prompt Extractor"]
    P --> RL{"TPM Token Bucket<br/>(per API key)"}
    RL -- "Exceeded" --> R429["429 Too Many Requests<br/>Retry-After + X-RateLimit-*"]
    RL -- "Allowed" --> RT["Radix Tree LPM<br/>(64B xxhash64 blocks, RLock)"]

    RT -- "match >= threshold<br/>healthy & < max_in_flight" --> HIT["Cache Hit<br/>Route to Warm Backend"]
    RT -- "miss / saturated / unhealthy" --> RING["Consistent Hash Ring<br/>(Bounded Loads, first N bytes)"]
    RING --> MISS["Cache Miss<br/>Select Healthy Backend"]

    HIT --> PX["Streaming Reverse Proxy<br/>(FlushInterval: -1)"]
    MISS --> PX

    PX --> B1["Backend 1 (vLLM)"]
    PX --> B2["Backend 2 (vLLM)"]
    PX --> B3["Backend 3 (vLLM)"]

    PX -. "Response Start (async)" .-> RT
    PX -. "usage.total_tokens (JSON/SSE)" .-> RL
    PX -. "TTFT, Hits, InFlight" .-> M["/metrics (Prometheus)"]
```

### Compressed Radix Prefix Index

```mermaid
flowchart TD
    Root["root"] --> Sys["edge: [h0, h1, ..., h31]<br/>shared 2KB system prompt<br/>backends: {vllm-1, vllm-2}"]
    Sys --> T1["edge: [h32, h33]<br/>conv-A turns 1..3<br/>backends: {vllm-1}"]
    Sys --> T2["edge: [h34, h35, h36]<br/>conv-B turns 1..4<br/>backends: {vllm-2}"]
    Root --> U1["edge: [x0, x1, x2]<br/>standalone prompt<br/>backends: {vllm-3}"]
```

---

## Core Components

| Component | Package | Key Design Decisions |
| :--- | :--- | :--- |
| **Prefix Index** | `internal/radix` | Thread-safe compressed trie over 64-byte `xxhash64` block digests. Read path takes only `sync.RWMutex.RLock()`, hashes blocks lazily on-the-fly (`0 B/op, 0 allocs/op`), and updates atomic read timestamps for second-chance leaf LRU eviction + immediate/background TTL expiry. |
| **Routing Engine** | `internal/router` | Non-mutating prompt extraction (`messages[].content` incl. multimodal parts, or `prompt`). On cache miss or saturation, falls back to Mirrokni et al. **Consistent Hashing with Bounded Loads** (`cap = ceil(c * (L+1)/N)` + hard `max_in_flight` CAS slots). Periodic `/health` polling + passive circuit breaker on 5xx/timeouts; async buffered Radix Tree updates on response start. |
| **TPM Rate Limiter** | `internal/ratelimit` | Per-tenant (`Authorization: Bearer` / `X-API-Key`) token buckets with `0 allocs/op` ingress BPE-style token estimation. Pass-through response sniffing reconciles actual `usage.total_tokens` from JSON or final SSE chunks (refunding overestimates; applying negative token debt for output-token overruns). |
| **Streaming Proxy** | `internal/proxy` | Shared `httputil.ReverseProxy` with tuned keep-alive `http.Transport` and `FlushInterval: -1` for zero-buffer SSE streaming (`X-Accel-Buffering: no`). Propagates mid-stream client disconnects (`context.Canceled`) without penalizing backend circuit breakers. |
| **Observability** | `internal/metrics` | Isolated Prometheus registry served at `/metrics`, plus `/healthz` and per-request routing/rate-limit headers. |
| **Simulator & Bench** | `cmd/mock-vllm`, `cmd/bench` | `mock-vllm` simulates per-node LRU paged KV-caches (chained block hashes, fast hit vs. slow miss prefill, SSE streaming). `bench` drives concurrent multi-turn workloads comparing Round-Robin vs. Prefix-Aware routing. |

---

## Benchmarks

Measured via `go run ./cmd/bench` (3 `mock-vllm` backends, `20ms` hit / `300ms` miss base TTFT, `40ms/KiB` uncached prefill, SSE streaming, concurrency = 12):

### Cache-Pressure Workload (18 shared ~2 KiB system prompts × 36 conversations × 5 turns = 180 reqs, 384 cache blocks/node)

| Metric | Round-Robin | Prefix-Aware | Improvement |
| :--- | ---: | ---: | :--- |
| Router Cache Hit Rate | 0.0% | **90.0%** | +90.0 pp |
| Backend KV-Cache Hit Rate | 45.0% | **90.0%** | +45.0 pp |
| TTFT Mean | 233.2 ms | **61.2 ms** | **3.81x faster** |
| TTFT p50 | 389.2 ms | **24.8 ms** | **15.71x faster** |
| TTFT p95 | 417.7 ms | **390.1 ms** | 1.07x *(10% cold misses)* |
| Throughput | 39.2 req/s | **149.9 req/s** | **3.82x** |

### High-Reuse Workload (10 shared system prompts × 50 conversations × 5 turns = 250 reqs)

| Metric | Round-Robin | Prefix-Aware | Improvement |
| :--- | ---: | ---: | :--- |
| Backend KV-Cache Hit Rate | 74.0% | **95.6%** | +21.6 pp |
| TTFT Mean | 124.2 ms | **40.8 ms** | **3.04x faster** |
| TTFT p95 | 410.8 ms | **27.0 ms** | **15.22x faster** |
| Throughput | 71.5 req/s | **201.9 req/s** | **2.82x** |

### Hot-Path Microbenchmarks (`go test -bench=. -benchmem`)

```text
BenchmarkLongestPrefixMatch-16    202.9 ns/op    0 B/op    0 allocs/op
BenchmarkInsertExistingPath-16    356.7 ns/op    0 B/op    0 allocs/op
BenchmarkEstimateTokens-16        171.1 ns/op    0 B/op    0 allocs/op
```

---

## Observability

**Injected Response Headers**
- `X-Router-Backend` — Selected upstream backend ID
- `X-Router-Cache-Hit` — `true` (Radix hit) or `false` (consistent-hash fallback)
- `X-Router-Prefix-Match-Bytes` — Longest matched KV-cache prefix length in bytes
- `X-RateLimit-Limit-Tokens`, `X-RateLimit-Remaining-Tokens`, `X-RateLimit-Reset-Tokens`, `Retry-After` (on `429`)

**Prometheus Metrics (`/metrics`)**
- `kestrel_requests_total{backend, cache_hit, status}` — Counter
- `kestrel_ttft_seconds` — Histogram (request receipt → first response byte written)
- `kestrel_prefix_match_ratio` — Histogram (`matched_bytes / prompt_bytes`)
- `kestrel_backend_inflight{backend}` — Gauge
- `kestrel_ratelimit_rejected_total` — Counter (`429` rejections)

---

## Quick Start

### 1. Run Unit, Concurrency, and 3-Node Failover Tests
```bash
go test -race -v ./...
```

### 2. Run Self-Contained Round-Robin vs. Prefix-Aware Benchmark
```bash
go run ./cmd/bench
```

### 3. Run Local 3-Node Cluster Manually
```bash
# Terminal 1–3: start mock inference backends
go run ./cmd/mock-vllm -id vllm-1 -listen :8001 &
go run ./cmd/mock-vllm -id vllm-2 -listen :8002 &
go run ./cmd/mock-vllm -id vllm-3 -listen :8003 &

# Start Kestrel (drains in-flight SSE streams cleanly on SIGINT/SIGTERM)
go run ./cmd/kestrel -config config.yaml

# Benchmark against the live router
go run ./cmd/bench -target http://127.0.0.1:8080
```

---

## Configuration & Env Overrides

Configured via [`config.yaml`](config.yaml) with `KESTREL_*` overrides:

- **Server / Routing**: `KESTREL_LISTEN_ADDR`, `KESTREL_ROUTING_MODE` (`prefix` \| `round_robin`), `KESTREL_BACKENDS` (`vllm-1=http://127.0.0.1:8001,vllm-2=http://127.0.0.1:8002`), `KESTREL_MIN_PREFIX_MATCH_BYTES`, `KESTREL_MAX_IN_FLIGHT`, `KESTREL_HASH_PREFIX_BYTES`, `KESTREL_BOUNDED_LOAD_FACTOR`
- **Radix Tree**: `KESTREL_RADIX_BLOCK_SIZE`, `KESTREL_RADIX_MAX_NODES`, `KESTREL_RADIX_TTL`, `KESTREL_RADIX_EVICT_INTERVAL`
- **Rate Limiter**: `KESTREL_RATELIMIT_ENABLED`, `KESTREL_RATELIMIT_DEFAULT_TPM`, `KESTREL_RATELIMIT_DEFAULT_BURST`

### Project Layout
```text
cmd/
  kestrel/        # Reverse proxy entrypoint + graceful shutdown
  mock-vllm/      # Simulated LRU KV-cache OpenAI/SSE backend
  bench/          # Round-Robin vs. Prefix-Aware benchmark CLI
internal/
  config/         # YAML loader, validation, KESTREL_* env overrides
  radix/          # Zero-alloc compressed Radix Tree + LRU/TTL eviction
  router/         # Prompt extractor, bounded-load hash ring, health & circuit breaker
  ratelimit/      # Per-tenant TPM token bucket + response usage reconciliation
  proxy/          # Zero-buffer SSE ReverseProxy, TTFT tracking, integration tests
  metrics/        # Prometheus registry & /metrics handler
  mockvllm/       # Reusable mock inference server core
```
