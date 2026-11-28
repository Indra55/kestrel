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

	"kestrel/internal/config"
	"kestrel/internal/metrics"
	"kestrel/internal/proxy"
	"kestrel/internal/radix"
	"kestrel/internal/ratelimit"
	"kestrel/internal/router"
)

func main() {
	configPath := flag.String("config", "config.yaml", "Path to YAML configuration file")
	listenOverride := flag.String("listen", "", "Override server listen address (e.g. :8080)")
	modeOverride := flag.String("mode", "", "Override routing mode: prefix or round_robin")
	flag.Parse()

	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{
		Level: slog.LevelInfo,
	}))

	cfg, err := config.Load(*configPath)
	if err != nil {
		logger.Error("failed to load configuration", "path", *configPath, "error", err)
		os.Exit(1)
	}
	if *listenOverride != "" {
		cfg.Server.ListenAddr = *listenOverride
	}
	if *modeOverride != "" {
		cfg.Routing.Mode = *modeOverride
		if err := cfg.Validate(); err != nil {
			logger.Error("invalid flag override", "error", err)
			os.Exit(1)
		}
	}

	tree := radix.New(radix.Config{
		BlockSize:     cfg.Radix.BlockSize,
		MaxNodes:      cfg.Radix.MaxNodes,
		TTL:           cfg.Radix.TTL,
		EvictInterval: cfg.Radix.EvictInterval,
	})
	defer tree.Close()

	rt, err := router.New(cfg.Backends, cfg.Routing, tree)
	if err != nil {
		logger.Error("failed to initialize router", "error", err)
		os.Exit(1)
	}
	defer rt.Close()

	limiter := ratelimit.New(cfg.RateLimit)
	defer limiter.Close()

	m := metrics.New()
	for _, b := range cfg.Backends {
		m.SetBackendInFlight(b.ID, 0)
	}

	p := proxy.New(cfg.Proxy, rt, limiter, m, logger)
	defer p.CloseIdleConnections()

	// Run an initial non-blocking health probe pass before serving traffic.
	initCtx, initCancel := context.WithTimeout(context.Background(), cfg.Routing.HealthCheckTimeout)
	rt.CheckHealthNow(initCtx)
	initCancel()

	srv := &http.Server{
		Addr:              cfg.Server.ListenAddr,
		Handler:           p.Handler(cfg.Server.MetricsPath),
		ReadHeaderTimeout: cfg.Server.ReadHeaderTimeout,
		IdleTimeout:       cfg.Server.IdleTimeout,
	}

	sigCtx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	errCh := make(chan error, 1)
	go func() {
		logger.Info("kestrel starting",
			"listen", cfg.Server.ListenAddr,
			"mode", cfg.Routing.Mode,
			"backends", len(cfg.Backends),
			"metrics_path", cfg.Server.MetricsPath,
		)
		if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			errCh <- err
		}
		close(errCh)
	}()

	select {
	case err := <-errCh:
		if err != nil {
			logger.Error("server exited with error", "error", err)
			os.Exit(1)
		}
	case <-sigCtx.Done():
		logger.Info("shutdown signal received; draining in-flight streaming requests",
			"timeout", cfg.Server.ShutdownTimeout,
		)
		shutdownTimeout := cfg.Server.ShutdownTimeout
		if shutdownTimeout <= 0 {
			shutdownTimeout = 30 * time.Second
		}
		drainCtx, drainCancel := context.WithTimeout(context.Background(), shutdownTimeout)
		defer drainCancel()

		if err := srv.Shutdown(drainCtx); err != nil {
			logger.Error("graceful shutdown timed out", "error", err)
			_ = srv.Close()
		} else {
			logger.Info("kestrel drained cleanly")
		}
	}
}
