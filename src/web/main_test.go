package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
)

func TestDashboardAndTelemetryRoutes(t *testing.T) {
	rootDir, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatalf("resolve root dir: %v", err)
	}

	srv := NewServer(rootDir)
	router := srv.NewRouter()

	// 1. GET / serves dashboard HTML
	wHome := httptest.NewRecorder()
	reqHome := httptest.NewRequest(http.MethodGet, "/", nil)
	router.ServeHTTP(wHome, reqHome)
	if wHome.Code != http.StatusOK {
		t.Fatalf("GET / expected 200, got %d", wHome.Code)
	}
	if !strings.Contains(wHome.Body.String(), "IRFC.NS") {
		t.Fatalf("GET / missing IRFC.NS dashboard content")
	}

	// 2. GET /health
	wHealth := httptest.NewRecorder()
	reqHealth := httptest.NewRequest(http.MethodGet, "/health", nil)
	router.ServeHTTP(wHealth, reqHealth)
	if wHealth.Code != http.StatusOK {
		t.Fatalf("GET /health expected 200, got %d", wHealth.Code)
	}

	// 3. GET /api/telemetry returns complete JSON payload
	wAPI := httptest.NewRecorder()
	reqAPI := httptest.NewRequest(http.MethodGet, "/api/telemetry", nil)
	router.ServeHTTP(wAPI, reqAPI)
	if wAPI.Code != http.StatusOK {
		t.Fatalf("GET /api/telemetry expected 200, got %d: %s", wAPI.Code, wAPI.Body.String())
	}

	var payload map[string]any
	if err := json.Unmarshal(wAPI.Body.Bytes(), &payload); err != nil {
		t.Fatalf("decode /api/telemetry JSON: %v", err)
	}

	requiredKeys := []string{
		"vitals", "anomaly", "history", "forecasts",
		"peer_spreads", "news_feed", "backtest_metrics",
	}
	for _, k := range requiredKeys {
		if _, ok := payload[k]; !ok {
			t.Fatalf("missing key %q in /api/telemetry payload", k)
		}
	}
}
