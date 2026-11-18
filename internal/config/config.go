package config

import (
	"errors"
	"fmt"
	"net/url"
	"os"
	"strconv"
	"strings"
	"time"

	"gopkg.in/yaml.v3"
)

// Config is the root configuration for kestrel.
type Config struct {
	Server    ServerConfig    `yaml:"server"`
	Backends  []BackendConfig `yaml:"backends"`
	Radix     RadixConfig     `yaml:"radix"`
	Routing   RoutingConfig   `yaml:"routing"`
	RateLimit RateLimitConfig `yaml:"ratelimit"`
	Proxy     ProxyConfig     `yaml:"proxy"`
}

// ServerConfig controls the HTTP listener and graceful shutdown behavior.
type ServerConfig struct {
	ListenAddr        string        `yaml:"listen_addr"`
	MetricsPath       string        `yaml:"metrics_path"`
	ReadHeaderTimeout time.Duration `yaml:"read_header_timeout"`
	IdleTimeout       time.Duration `yaml:"idle_timeout"`
	ShutdownTimeout   time.Duration `yaml:"shutdown_timeout"`
}

// BackendConfig describes a single upstream OpenAI-compatible inference server.
type BackendConfig struct {
	ID          string `yaml:"id"`
	URL         string `yaml:"url"`
	Weight      int    `yaml:"weight"`
	MaxInFlight int    `yaml:"max_in_flight,omitempty"`
}

// RadixConfig configures the prefix-index radix tree.
type RadixConfig struct {
	BlockSize     int           `yaml:"block_size"`
	MaxNodes      int           `yaml:"max_nodes"`
	TTL           time.Duration `yaml:"ttl"`
	EvictInterval time.Duration `yaml:"evict_interval"`
}

// RoutingConfig controls prefix-matching thresholds, bounded-load consistent
// hashing, health checks, and passive circuit breaking.
type RoutingConfig struct {
	Mode                   string        `yaml:"mode"` // "prefix" or "round_robin"
	MinPrefixMatchBytes    int           `yaml:"min_prefix_match_bytes"`
	MaxInFlightPerBackend  int           `yaml:"max_in_flight_per_backend"`
	HashPrefixBytes        int           `yaml:"hash_prefix_bytes"`
	ConsistentHashReplicas int           `yaml:"consistent_hash_replicas"`
	BoundedLoadFactor      float64       `yaml:"bounded_load_factor"`
	HealthCheckPath        string        `yaml:"health_check_path"`
	HealthCheckInterval    time.Duration `yaml:"health_check_interval"`
	HealthCheckTimeout     time.Duration `yaml:"health_check_timeout"`
	CircuitBreakerFailures int           `yaml:"circuit_breaker_failures"`
	CircuitBreakerCooldown time.Duration `yaml:"circuit_breaker_cooldown"`
}

// TenantLimit defines per-API-key token bucket limits.
type TenantLimit struct {
	TPM         int64 `yaml:"tpm"`
	BurstTokens int64 `yaml:"burst_tokens"`
}

// RateLimitConfig controls token-aware per-tenant rate limiting.
type RateLimitConfig struct {
	Enabled            bool                   `yaml:"enabled"`
	DefaultTPM         int64                  `yaml:"default_tpm"`
	DefaultBurstTokens int64                  `yaml:"default_burst_tokens"`
	CleanupInterval    time.Duration          `yaml:"cleanup_interval"`
	TenantTTL          time.Duration          `yaml:"tenant_ttl"`
	Tenants            map[string]TenantLimit `yaml:"tenants"`
}

// ProxyConfig tunes the upstream HTTP transport and request body buffering.
type ProxyConfig struct {
	MaxIdleConns          int           `yaml:"max_idle_conns"`
	MaxIdleConnsPerHost   int           `yaml:"max_idle_conns_per_host"`
	IdleConnTimeout       time.Duration `yaml:"idle_conn_timeout"`
	DialTimeout           time.Duration `yaml:"dial_timeout"`
	ResponseHeaderTimeout time.Duration `yaml:"response_header_timeout"`
	MaxBodyBytes          int64         `yaml:"max_body_bytes"`
}

// Default returns a Config populated with production-safe defaults.
func Default() *Config {
	return &Config{
		Server: ServerConfig{
			ListenAddr:        ":8080",
			MetricsPath:       "/metrics",
			ReadHeaderTimeout: 10 * time.Second,
			IdleTimeout:       120 * time.Second,
			ShutdownTimeout:   30 * time.Second,
		},
		Radix: RadixConfig{
			BlockSize:     64,
			MaxNodes:      100_000,
			TTL:           5 * time.Minute,
			EvictInterval: 30 * time.Second,
		},
		Routing: RoutingConfig{
			Mode:                   "prefix",
			MinPrefixMatchBytes:    128,
			MaxInFlightPerBackend:  64,
			HashPrefixBytes:        256,
			ConsistentHashReplicas: 150,
			BoundedLoadFactor:      1.25,
			HealthCheckPath:        "/health",
			HealthCheckInterval:    5 * time.Second,
			HealthCheckTimeout:     2 * time.Second,
			CircuitBreakerFailures: 3,
			CircuitBreakerCooldown: 15 * time.Second,
		},
		RateLimit: RateLimitConfig{
			Enabled:            true,
			DefaultTPM:         100_000,
			DefaultBurstTokens: 20_000,
			CleanupInterval:    1 * time.Minute,
			TenantTTL:          10 * time.Minute,
			Tenants:            map[string]TenantLimit{},
		},
		Proxy: ProxyConfig{
			MaxIdleConns:          512,
			MaxIdleConnsPerHost:   128,
			IdleConnTimeout:       90 * time.Second,
			DialTimeout:           5 * time.Second,
			ResponseHeaderTimeout: 120 * time.Second,
			MaxBodyBytes:          10 << 20, // 10 MiB
		},
	}
}

// Load reads configuration from a YAML file (if path is non-empty), applies
// KESTREL_* environment variable overrides, normalizes defaults, and validates.
func Load(path string) (*Config, error) {
	cfg := Default()

	if path != "" {
		raw, err := os.ReadFile(path)
		if err != nil {
			return nil, fmt.Errorf("read config %q: %w", path, err)
		}
		if err := yaml.Unmarshal(raw, cfg); err != nil {
			return nil, fmt.Errorf("parse config %q: %w", path, err)
		}
	}

	if err := applyEnvOverrides(cfg, os.LookupEnv); err != nil {
		return nil, err
	}

	cfg.normalize()
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	return cfg, nil
}

func (c *Config) normalize() {
	if c.RateLimit.Tenants == nil {
		c.RateLimit.Tenants = map[string]TenantLimit{}
	}
	if c.RateLimit.DefaultBurstTokens <= 0 && c.RateLimit.DefaultTPM > 0 {
		c.RateLimit.DefaultBurstTokens = c.RateLimit.DefaultTPM
	}
	for i := range c.Backends {
		if c.Backends[i].Weight <= 0 {
			c.Backends[i].Weight = 1
		}
		if c.Backends[i].MaxInFlight <= 0 {
			c.Backends[i].MaxInFlight = c.Routing.MaxInFlightPerBackend
		}
		if c.Backends[i].ID == "" {
			c.Backends[i].ID = fmt.Sprintf("backend-%d", i+1)
		}
	}
	for k, t := range c.RateLimit.Tenants {
		if t.BurstTokens <= 0 && t.TPM > 0 {
			t.BurstTokens = t.TPM
			c.RateLimit.Tenants[k] = t
		}
	}
}

// Validate checks that all required fields are present and within sensible bounds.
func (c *Config) Validate() error {
	var errs []error

	if strings.TrimSpace(c.Server.ListenAddr) == "" {
		errs = append(errs, errors.New("server.listen_addr must not be empty"))
	}
	if len(c.Backends) == 0 {
		errs = append(errs, errors.New("at least one backend must be configured"))
	}

	seenIDs := make(map[string]struct{}, len(c.Backends))
	for i, b := range c.Backends {
		if strings.TrimSpace(b.ID) == "" {
			errs = append(errs, fmt.Errorf("backends[%d].id must not be empty", i))
		} else if _, dup := seenIDs[b.ID]; dup {
			errs = append(errs, fmt.Errorf("duplicate backend id %q", b.ID))
		} else {
			seenIDs[b.ID] = struct{}{}
		}
		u, err := url.Parse(b.URL)
		if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
			errs = append(errs, fmt.Errorf("backends[%d].url %q must be a valid http(s) URL", i, b.URL))
		}
		if b.MaxInFlight <= 0 {
			errs = append(errs, fmt.Errorf("backends[%d].max_in_flight must be > 0", i))
		}
	}

	if c.Radix.BlockSize <= 0 {
		errs = append(errs, errors.New("radix.block_size must be > 0"))
	}
	if c.Radix.MaxNodes <= 0 {
		errs = append(errs, errors.New("radix.max_nodes must be > 0"))
	}
	if c.Radix.TTL < 0 {
		errs = append(errs, errors.New("radix.ttl must be >= 0"))
	}
	if c.Radix.EvictInterval < 0 {
		errs = append(errs, errors.New("radix.evict_interval must be >= 0"))
	}

	switch c.Routing.Mode {
	case "prefix", "round_robin":
	default:
		errs = append(errs, fmt.Errorf("routing.mode %q must be \"prefix\" or \"round_robin\"", c.Routing.Mode))
	}
	if c.Routing.MinPrefixMatchBytes < 0 {
		errs = append(errs, errors.New("routing.min_prefix_match_bytes must be >= 0"))
	}
	if c.Routing.MaxInFlightPerBackend <= 0 {
		errs = append(errs, errors.New("routing.max_in_flight_per_backend must be > 0"))
	}
	if c.Routing.HashPrefixBytes <= 0 {
		errs = append(errs, errors.New("routing.hash_prefix_bytes must be > 0"))
	}
	if c.Routing.ConsistentHashReplicas <= 0 {
		errs = append(errs, errors.New("routing.consistent_hash_replicas must be > 0"))
	}
	if c.Routing.BoundedLoadFactor < 1.0 {
		errs = append(errs, errors.New("routing.bounded_load_factor must be >= 1.0"))
	}
	if c.Routing.CircuitBreakerFailures <= 0 {
		errs = append(errs, errors.New("routing.circuit_breaker_failures must be > 0"))
	}

	if c.RateLimit.Enabled {
		if c.RateLimit.DefaultTPM <= 0 {
			errs = append(errs, errors.New("ratelimit.default_tpm must be > 0 when rate limiting is enabled"))
		}
		if c.RateLimit.DefaultBurstTokens <= 0 {
			errs = append(errs, errors.New("ratelimit.default_burst_tokens must be > 0 when rate limiting is enabled"))
		}
		for k, t := range c.RateLimit.Tenants {
			if t.TPM <= 0 {
				errs = append(errs, fmt.Errorf("ratelimit.tenants[%q].tpm must be > 0", k))
			}
			if t.BurstTokens <= 0 {
				errs = append(errs, fmt.Errorf("ratelimit.tenants[%q].burst_tokens must be > 0", k))
			}
		}
	}

	if c.Proxy.MaxBodyBytes <= 0 {
		errs = append(errs, errors.New("proxy.max_body_bytes must be > 0"))
	}

	return errors.Join(errs...)
}

func applyEnvOverrides(cfg *Config, lookup func(string) (string, bool)) error {
	if v, ok := lookup("KESTREL_LISTEN_ADDR"); ok && v != "" {
		cfg.Server.ListenAddr = v
	}
	if v, ok := lookup("KESTREL_ROUTING_MODE"); ok && v != "" {
		cfg.Routing.Mode = strings.ToLower(strings.TrimSpace(v))
	}
	if v, ok := lookup("KESTREL_BACKENDS"); ok && strings.TrimSpace(v) != "" {
		backends, err := parseBackendsEnv(v)
		if err != nil {
			return fmt.Errorf("KESTREL_BACKENDS: %w", err)
		}
		cfg.Backends = backends
	}
	if err := overrideInt(lookup, "KESTREL_RADIX_BLOCK_SIZE", &cfg.Radix.BlockSize); err != nil {
		return err
	}
	if err := overrideInt(lookup, "KESTREL_RADIX_MAX_NODES", &cfg.Radix.MaxNodes); err != nil {
		return err
	}
	if err := overrideDuration(lookup, "KESTREL_RADIX_TTL", &cfg.Radix.TTL); err != nil {
		return err
	}
	if err := overrideDuration(lookup, "KESTREL_RADIX_EVICT_INTERVAL", &cfg.Radix.EvictInterval); err != nil {
		return err
	}
	if err := overrideInt(lookup, "KESTREL_MIN_PREFIX_MATCH_BYTES", &cfg.Routing.MinPrefixMatchBytes); err != nil {
		return err
	}
	if err := overrideInt(lookup, "KESTREL_MAX_IN_FLIGHT", &cfg.Routing.MaxInFlightPerBackend); err != nil {
		return err
	}
	if err := overrideInt(lookup, "KESTREL_HASH_PREFIX_BYTES", &cfg.Routing.HashPrefixBytes); err != nil {
		return err
	}
	if err := overrideFloat(lookup, "KESTREL_BOUNDED_LOAD_FACTOR", &cfg.Routing.BoundedLoadFactor); err != nil {
		return err
	}
	if err := overrideBool(lookup, "KESTREL_RATELIMIT_ENABLED", &cfg.RateLimit.Enabled); err != nil {
		return err
	}
	if err := overrideInt64(lookup, "KESTREL_RATELIMIT_DEFAULT_TPM", &cfg.RateLimit.DefaultTPM); err != nil {
		return err
	}
	if err := overrideInt64(lookup, "KESTREL_RATELIMIT_DEFAULT_BURST", &cfg.RateLimit.DefaultBurstTokens); err != nil {
		return err
	}
	return nil
}

// parseBackendsEnv parses comma-separated "id=url" or "url" specifications.
func parseBackendsEnv(raw string) ([]BackendConfig, error) {
	parts := strings.Split(raw, ",")
	out := make([]BackendConfig, 0, len(parts))
	for i, part := range parts {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		var id, rawURL string
		if eq := strings.IndexByte(part, '='); eq > 0 && !strings.HasPrefix(part, "http://") && !strings.HasPrefix(part, "https://") {
			id = strings.TrimSpace(part[:eq])
			rawURL = strings.TrimSpace(part[eq+1:])
		} else {
			id = fmt.Sprintf("backend-%d", i+1)
			rawURL = part
		}
		if rawURL == "" {
			return nil, fmt.Errorf("empty URL in entry %q", part)
		}
		out = append(out, BackendConfig{ID: id, URL: rawURL, Weight: 1})
	}
	if len(out) == 0 {
		return nil, errors.New("no valid backends found")
	}
	return out, nil
}

func overrideInt(lookup func(string) (string, bool), key string, dst *int) error {
	v, ok := lookup(key)
	if !ok || strings.TrimSpace(v) == "" {
		return nil
	}
	n, err := strconv.Atoi(strings.TrimSpace(v))
	if err != nil {
		return fmt.Errorf("%s: invalid int %q: %w", key, v, err)
	}
	*dst = n
	return nil
}

func overrideInt64(lookup func(string) (string, bool), key string, dst *int64) error {
	v, ok := lookup(key)
	if !ok || strings.TrimSpace(v) == "" {
		return nil
	}
	n, err := strconv.ParseInt(strings.TrimSpace(v), 10, 64)
	if err != nil {
		return fmt.Errorf("%s: invalid int64 %q: %w", key, v, err)
	}
	*dst = n
	return nil
}

func overrideFloat(lookup func(string) (string, bool), key string, dst *float64) error {
	v, ok := lookup(key)
	if !ok || strings.TrimSpace(v) == "" {
		return nil
	}
	f, err := strconv.ParseFloat(strings.TrimSpace(v), 64)
	if err != nil {
		return fmt.Errorf("%s: invalid float %q: %w", key, v, err)
	}
	*dst = f
	return nil
}

func overrideBool(lookup func(string) (string, bool), key string, dst *bool) error {
	v, ok := lookup(key)
	if !ok || strings.TrimSpace(v) == "" {
		return nil
	}
	b, err := strconv.ParseBool(strings.TrimSpace(v))
	if err != nil {
		return fmt.Errorf("%s: invalid bool %q: %w", key, v, err)
	}
	*dst = b
	return nil
}

func overrideDuration(lookup func(string) (string, bool), key string, dst *time.Duration) error {
	v, ok := lookup(key)
	if !ok || strings.TrimSpace(v) == "" {
		return nil
	}
	d, err := time.ParseDuration(strings.TrimSpace(v))
	if err != nil {
		return fmt.Errorf("%s: invalid duration %q: %w", key, v, err)
	}
	*dst = d
	return nil
}
