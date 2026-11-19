package config

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestLoadFromYAMLAndEnvOverrides(t *testing.T) {
	dir := t.TempDir()
	cfgPath := filepath.Join(dir, "config.yaml")

	yamlData := `
server:
  listen_addr: ":9090"
backends:
  - id: "node-a"
    url: "http://127.0.0.1:9001"
  - id: "node-b"
    url: "http://127.0.0.1:9002"
radix:
  block_size: 32
  max_nodes: 5000
  ttl: 2m
routing:
  min_prefix_match_bytes: 96
  max_in_flight_per_backend: 32
ratelimit:
  enabled: true
  default_tpm: 50000
`
	if err := os.WriteFile(cfgPath, []byte(yamlData), 0o644); err != nil {
		t.Fatalf("write temp config: %v", err)
	}

	t.Setenv("KESTREL_RADIX_MAX_NODES", "12345")
	t.Setenv("KESTREL_MIN_PREFIX_MATCH_BYTES", "256")
	t.Setenv("KESTREL_RATELIMIT_DEFAULT_TPM", "75000")
	t.Setenv("KESTREL_BACKENDS", "gpu1=http://10.0.0.1:8000,gpu2=http://10.0.0.2:8000")

	cfg, err := Load(cfgPath)
	if err != nil {
		t.Fatalf("Load failed: %v", err)
	}

	if cfg.Server.ListenAddr != ":9090" {
		t.Fatalf("ListenAddr = %q, want :9090", cfg.Server.ListenAddr)
	}
	if cfg.Radix.BlockSize != 32 {
		t.Fatalf("BlockSize = %d, want 32", cfg.Radix.BlockSize)
	}
	if cfg.Radix.MaxNodes != 12345 {
		t.Fatalf("MaxNodes = %d, want 12345", cfg.Radix.MaxNodes)
	}
	if cfg.Radix.TTL != 2*time.Minute {
		t.Fatalf("TTL = %v, want 2m", cfg.Radix.TTL)
	}
	if cfg.Routing.MinPrefixMatchBytes != 256 {
		t.Fatalf("MinPrefixMatchBytes = %d, want 256", cfg.Routing.MinPrefixMatchBytes)
	}
	if cfg.RateLimit.DefaultTPM != 75000 {
		t.Fatalf("DefaultTPM = %d, want 75000", cfg.RateLimit.DefaultTPM)
	}
	if len(cfg.Backends) != 2 || cfg.Backends[0].ID != "gpu1" || cfg.Backends[1].URL != "http://10.0.0.2:8000" {
		t.Fatalf("unexpected backends: %+v", cfg.Backends)
	}
	if cfg.Backends[0].MaxInFlight != 32 {
		t.Fatalf("expected inherited MaxInFlight=32, got %d", cfg.Backends[0].MaxInFlight)
	}
}

func TestLoadRepoConfig(t *testing.T) {
	cfg, err := Load(filepath.Join("..", "..", "config.yaml"))
	if err != nil {
		t.Fatalf("Load repo config.yaml failed: %v", err)
	}
	if len(cfg.Backends) != 3 {
		t.Fatalf("expected 3 backends in config.yaml, got %d", len(cfg.Backends))
	}
}

func TestValidateErrors(t *testing.T) {
	cfg := Default()
	if err := cfg.Validate(); err == nil {
		t.Fatal("expected validation error when no backends are configured")
	}

	cfg.Backends = []BackendConfig{
		{ID: "dup", URL: "http://127.0.0.1:8001", MaxInFlight: 10},
		{ID: "dup", URL: "ftp://bad-scheme", MaxInFlight: 10},
	}
	cfg.Routing.Mode = "invalid"
	if err := cfg.Validate(); err == nil {
		t.Fatal("expected validation errors for duplicate ID, invalid scheme, and bad routing mode")
	}
}
