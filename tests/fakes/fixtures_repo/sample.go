// Package config is a sample config-loading module used as a golden fixture
// for code chunking tests.
package config

import "encoding/json"

const DefaultConfigPath = "config.json"

// ParseConfig parses a JSON config string into a Config.
func ParseConfig(raw string) (*Config, error) {
	var cfg Config
	if err := json.Unmarshal([]byte(raw), &cfg); err != nil {
		return nil, err
	}
	return &cfg, nil
}

// Config holds loaded configuration values.
type Config struct {
	Path string
}

// Load reads the config file from disk and parses it.
func (c *Config) Load() (*Config, error) {
	return ParseConfig(c.Path)
}
