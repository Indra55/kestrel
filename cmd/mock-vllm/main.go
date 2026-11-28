package main

import (
	"context"
	"errors"
	"flag"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"kestrel/internal/mockvllm"
)

func main() {
	id := flag.String("id", "vllm-1", "Mock backend identifier")
	listen := flag.String("listen", ":8001", "HTTP listen address")
	blockSize := flag.Int("block-size", 64, "Simulated KV-cache block size in bytes")
	cacheBlocks := flag.Int("cache-blocks", 8192, "Local LRU KV-cache capacity in blocks")
	hitMs := flag.Int("hit-ms", 20, "Base TTFT in ms on local KV-cache hit")
	missMs := flag.Int("miss-ms", 300, "Base TTFT in ms on local KV-cache miss")
	uncachedMsPerKB := flag.Int("uncached-ms-per-kb", 40, "Additional prefill ms per KiB of uncached prompt")
	tokens := flag.Int("tokens", 12, "Simulated output tokens per request")
	tokenMs := flag.Int("token-ms", 5, "Simulated inter-token streaming delay in ms")
	flag.Parse()

	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelInfo}))

	mockSrv := mockvllm.New(mockvllm.Config{
		ID:              *id,
		BlockSize:       *blockSize,
		MaxCacheBlocks:  *cacheBlocks,
		HitBaseLatency:  time.Duration(*hitMs) * time.Millisecond,
		MissBaseLatency: time.Duration(*missMs) * time.Millisecond,
		UncachedPerKB:   time.Duration(*uncachedMsPerKB) * time.Millisecond,
		OutputTokens:    *tokens,
		InterTokenDelay: time.Duration(*tokenMs) * time.Millisecond,
	})

	srv := &http.Server{
		Addr:              *listen,
		Handler:           mockSrv.Handler(),
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       120 * time.Second,
	}

	sigCtx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	go func() {
		logger.Info("mock-vllm starting", "id", *id, "listen", *listen, "hit_ms", *hitMs, "miss_ms", *missMs)
		if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			logger.Error("mock-vllm failed", "error", err)
			os.Exit(1)
		}
	}()

	<-sigCtx.Done()
	logger.Info("mock-vllm shutting down", "id", *id)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	_ = srv.Shutdown(ctx)
}
