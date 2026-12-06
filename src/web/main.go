package main

import (
	"database/sql"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"math"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"sync"
	"time"

	"github.com/gin-gonic/gin"
	_ "modernc.org/sqlite"
)

type RefreshState struct {
	Running         bool    `json:"running"`
	LastStartedUTC  *string `json:"last_started_utc"`
	LastFinishedUTC *string `json:"last_finished_utc"`
	LastError       *string `json:"last_error"`
}

type LiveQuote struct {
	Ticker       string           `json:"ticker"`
	LivePrice    float64          `json:"live_price"`
	DayHigh      float64          `json:"day_high"`
	DayLow       float64          `json:"day_low"`
	Volume       float64          `json:"volume"`
	MarketTime   string           `json:"market_time_ist"`
	FetchedAtIST string           `json:"fetched_at_ist"`
	Source       string           `json:"source"`
	Intraday     []map[string]any `json:"intraday"`
	cachedAt     time.Time
}

type Server struct {
	rootDir   string
	staticDir string
	dbPath    string
	httpCli   *http.Client
	mu        sync.Mutex
	refresh   RefreshState
	liveMu    sync.Mutex
	liveCache map[string]*LiveQuote
}

func main() {
	port := flag.Int("port", 8000, "HTTP listen port")
	host := flag.String("host", "0.0.0.0", "HTTP bind address")
	root := flag.String("root", "", "Project root directory")
	flag.Parse()

	rootDir := *root
	if rootDir == "" {
		wd, err := os.Getwd()
		if err != nil {
			log.Fatalf("resolve working directory: %v", err)
		}
		rootDir = detectProjectRoot(wd)
	}

	srv := NewServer(rootDir)
	srv.startMarketHoursRefresher("IRFC.NS", 5)
	router := srv.NewRouter()

	addr := fmt.Sprintf("%s:%d", *host, *port)
	log.Printf("IRFC Telemetry Go/Gin server listening on http://%s (root=%s)", addr, rootDir)
	if err := router.Run(addr); err != nil {
		log.Fatalf("server exited: %v", err)
	}
}

func detectProjectRoot(start string) string {
	candidates := []string{
		start,
		filepath.Dir(start),
		filepath.Dir(filepath.Dir(start)),
	}
	for _, dir := range candidates {
		if _, err := os.Stat(filepath.Join(dir, "cli.py")); err == nil {
			return dir
		}
	}
	return start
}

func NewServer(rootDir string) *Server {
	return &Server{
		rootDir:   rootDir,
		staticDir: filepath.Join(rootDir, "src", "web", "static"),
		dbPath:    filepath.Join(rootDir, "data", "telemetry.db"),
		httpCli:   &http.Client{Timeout: 6 * time.Second},
		liveCache: map[string]*LiveQuote{},
	}
}

func (s *Server) NewRouter() *gin.Engine {
	gin.SetMode(gin.ReleaseMode)
	r := gin.New()
	r.Use(gin.Recovery())

	r.Static("/static", s.staticDir)
	r.GET("/", s.handleIndex)
	r.GET("/health", s.handleHealth)
	r.GET("/api/live", s.handleLiveQuote)
	r.GET("/api/telemetry", s.handleTelemetry)
	r.POST("/api/refresh", s.handleRefresh)
	r.GET("/api/refresh/status", s.handleRefreshStatus)
	return r
}

func istLocation() *time.Location {
	loc, err := time.LoadLocation("Asia/Kolkata")
	if err != nil {
		return time.FixedZone("IST", 5*3600+30*60)
	}
	return loc
}

func (s *Server) startMarketHoursRefresher(ticker string, horizon int) {
	go func() {
		loc := istLocation()
		tick := time.NewTicker(30 * time.Minute)
		defer tick.Stop()
		lastPostCloseDay := ""
		for range tick.C {
			now := time.Now().In(loc)
			wd := now.Weekday()
			if wd == time.Saturday || wd == time.Sunday {
				continue
			}
			mins := now.Hour()*60 + now.Minute()
			inMarket := mins >= 9*60+15 && mins <= 15*60+35
			todayStr := now.Format("2006-01-02")
			postCloseDue := mins >= 16*60 && mins <= 16*60+45 && lastPostCloseDay != todayStr
			if !inMarket && !postCloseDue {
				continue
			}
			if postCloseDue {
				lastPostCloseDay = todayStr
			}
			s.mu.Lock()
			if s.refresh.Running {
				s.mu.Unlock()
				continue
			}
			started := time.Now().UTC().Format(time.RFC3339)
			s.refresh.Running = true
			s.refresh.LastStartedUTC = &started
			s.refresh.LastError = nil
			s.mu.Unlock()
			s.runRefreshPipeline(ticker, horizon)
		}
	}()
}

func (s *Server) fetchLiveQuote(ticker string) (*LiveQuote, error) {
	s.liveMu.Lock()
	if cached, ok := s.liveCache[ticker]; ok && time.Since(cached.cachedAt) < 15*time.Second {
		s.liveMu.Unlock()
		return cached, nil
	}
	s.liveMu.Unlock()

	url := fmt.Sprintf("https://query1.finance.yahoo.com/v8/finance/chart/%s?interval=15m&range=5d", ticker)
	req, err := http.NewRequest(http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/128.0.0.0 Safari/537.36")

	resp, err := s.httpCli.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("yahoo live status %d", resp.StatusCode)
	}

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}

	var parsed struct {
		Chart struct {
			Result []struct {
				Meta struct {
					RegularMarketPrice   float64 `json:"regularMarketPrice"`
					RegularMarketDayHigh float64 `json:"regularMarketDayHigh"`
					RegularMarketDayLow  float64 `json:"regularMarketDayLow"`
					RegularMarketVolume  float64 `json:"regularMarketVolume"`
					RegularMarketTime    int64   `json:"regularMarketTime"`
				} `json:"meta"`
				Timestamp  []int64 `json:"timestamp"`
				Indicators struct {
					Quote []struct {
						Open   []*float64 `json:"open"`
						High   []*float64 `json:"high"`
						Low    []*float64 `json:"low"`
						Close  []*float64 `json:"close"`
						Volume []*float64 `json:"volume"`
					} `json:"quote"`
				} `json:"indicators"`
			} `json:"result"`
		} `json:"chart"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil {
		return nil, err
	}
	if len(parsed.Chart.Result) == 0 {
		return nil, fmt.Errorf("empty chart result for %s", ticker)
	}

	res := parsed.Chart.Result[0]
	loc := istLocation()
	bars := make([]map[string]any, 0, len(res.Timestamp))
	if len(res.Indicators.Quote) > 0 {
		q := res.Indicators.Quote[0]
		for i, ts := range res.Timestamp {
			if i >= len(q.Open) || i >= len(q.High) || i >= len(q.Low) || i >= len(q.Close) {
				continue
			}
			if q.Open[i] == nil || q.High[i] == nil || q.Low[i] == nil || q.Close[i] == nil {
				continue
			}
			o, h, l, cl := *q.Open[i], *q.High[i], *q.Low[i], *q.Close[i]
			if math.IsNaN(cl) || cl <= 0 {
				continue
			}
			vol := 0.0
			if i < len(q.Volume) && q.Volume[i] != nil && !math.IsNaN(*q.Volume[i]) {
				vol = *q.Volume[i]
			}
			t := time.Unix(ts, 0).In(loc)
			bars = append(bars, map[string]any{
				"date":   t.Format("2006-01-02 15:04"),
				"day":    t.Format("2006-01-02"),
				"open":   math.Round(o*100) / 100,
				"high":   math.Round(h*100) / 100,
				"low":    math.Round(l*100) / 100,
				"close":  math.Round(cl*100) / 100,
				"volume": vol,
			})
		}
	}

	mktTime := time.Now().In(loc)
	if res.Meta.RegularMarketTime > 0 {
		mktTime = time.Unix(res.Meta.RegularMarketTime, 0).In(loc)
	}

	quote := &LiveQuote{
		Ticker:       ticker,
		LivePrice:    math.Round(res.Meta.RegularMarketPrice*100) / 100,
		DayHigh:      math.Round(res.Meta.RegularMarketDayHigh*100) / 100,
		DayLow:       math.Round(res.Meta.RegularMarketDayLow*100) / 100,
		Volume:       res.Meta.RegularMarketVolume,
		MarketTime:   mktTime.Format("2006-01-02 15:04:05 IST"),
		FetchedAtIST: time.Now().In(loc).Format("15:04:05 IST"),
		Source:       "yahoo_live",
		Intraday:     bars,
		cachedAt:     time.Now(),
	}

	s.liveMu.Lock()
	s.liveCache[ticker] = quote
	s.liveMu.Unlock()
	return quote, nil
}

func (s *Server) handleLiveQuote(c *gin.Context) {
	ticker := c.DefaultQuery("ticker", "IRFC.NS")
	q, err := s.fetchLiveQuote(ticker)
	if err != nil {
		c.JSON(http.StatusOK, gin.H{"live": false, "error": err.Error()})
		return
	}
	c.JSON(http.StatusOK, gin.H{"live": true, "quote": q})
}

func (s *Server) handleIndex(c *gin.Context) {
	c.File(filepath.Join(s.staticDir, "index.html"))
}

func (s *Server) handleHealth(c *gin.Context) {
	c.JSON(http.StatusOK, gin.H{"status": "ok", "backend": "go-gin"})
}

func (s *Server) handleRefreshStatus(c *gin.Context) {
	s.mu.Lock()
	state := s.refresh
	s.mu.Unlock()
	c.JSON(http.StatusOK, state)
}

func (s *Server) handleRefresh(c *gin.Context) {
	ticker := c.DefaultQuery("ticker", "IRFC.NS")
	horizonStr := c.DefaultQuery("horizon", "5")
	horizon, err := strconv.Atoi(horizonStr)
	if err != nil || horizon < 1 || horizon > 15 {
		horizon = 5
	}

	s.mu.Lock()
	if s.refresh.Running {
		state := s.refresh
		s.mu.Unlock()
		c.JSON(http.StatusOK, gin.H{"status": "already_running", "state": state})
		return
	}
	now := time.Now().UTC().Format(time.RFC3339)
	s.refresh.Running = true
	s.refresh.LastStartedUTC = &now
	s.refresh.LastError = nil
	s.mu.Unlock()

	go s.runRefreshPipeline(ticker, horizon)
	c.JSON(http.StatusOK, gin.H{"status": "refresh_started", "ticker": ticker, "horizon": horizon})
}

func (s *Server) runRefreshPipeline(ticker string, horizon int) {
	pyBin := filepath.Join(s.rootDir, ".venv", "bin", "python")
	cliPath := filepath.Join(s.rootDir, "cli.py")
	hStr := strconv.Itoa(horizon)

	steps := [][]string{
		{cliPath, "collect", "--ticker", ticker},
		{cliPath, "curate", "--ticker", ticker, "--horizon", hStr},
		{cliPath, "predict", "--ticker", ticker, "--horizon", hStr},
	}

	var runErr error
	for _, args := range steps {
		cmd := exec.Command(pyBin, args...)
		cmd.Dir = s.rootDir
		out, err := cmd.CombinedOutput()
		if err != nil {
			runErr = fmt.Errorf("%s failed: %v (%s)", args[1], err, string(out))
			break
		}
	}

	fin := time.Now().UTC().Format(time.RFC3339)
	s.mu.Lock()
	s.refresh.Running = false
	s.refresh.LastFinishedUTC = &fin
	if runErr != nil {
		msg := runErr.Error()
		s.refresh.LastError = &msg
	}
	s.mu.Unlock()
}

func (s *Server) handleTelemetry(c *gin.Context) {
	ticker := c.DefaultQuery("ticker", "IRFC.NS")
	barsLimit, err := strconv.Atoi(c.DefaultQuery("bars", "2500"))
	if err != nil || barsLimit < 20 || barsLimit > 5000 {
		barsLimit = 2500
	}

	db, err := sql.Open("sqlite", s.dbPath)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}
	defer db.Close()

	snapshot := queryLatestSnapshot(db, ticker)
	anomaly := queryLatestAnomaly(db, ticker)
	forecasts, forecastMeta := queryLatestForecasts(db, ticker)
	newsFeed := queryRecentNews(db, 35)
	reconciliations, ledgerStats := queryOnlineLedger(db, ticker, 25)
	onlineState := readJSONMap(filepath.Join(s.rootDir, "models", "online_corrector_state.json"))
	onlineState["reconciliations"] = reconciliations
	onlineState["ledger_stats"] = ledgerStats

	historyPayload := readJSONMap(filepath.Join(s.rootDir, "data", "curated", "history_latest.json"))
	bars := sliceLastBars(historyPayload["bars"], barsLimit)
	intraday := historyPayload["intraday"]
	if intraday == nil {
		intraday = []any{}
	}
	anomalyMarkers := historyPayload["anomaly_markers"]
	if anomalyMarkers == nil {
		anomalyMarkers = []any{}
	}

	rawSnap := readJSONMap(filepath.Join(s.rootDir, "data", "raw", "telemetry_snapshot.json"))
	metrics := readJSONMap(filepath.Join(s.rootDir, "outputs", "metrics.json"))
	horizonForecasts := readJSONMap(filepath.Join(s.rootDir, "data", "curated", "horizon_forecasts.json"))

	vitals := buildVitals(ticker, bars, snapshot, rawSnap)
	var liveMeta map[string]any
	if liveQ, liveErr := s.fetchLiveQuote(ticker); liveErr == nil && liveQ.LivePrice > 0 {
		vitals["close_price"] = liveQ.LivePrice
		if liveQ.DayHigh > 0 {
			vitals["day_high"] = liveQ.DayHigh
		}
		if liveQ.DayLow > 0 {
			vitals["day_low"] = liveQ.DayLow
		}
		vitals["market_time_ist"] = liveQ.MarketTime
		vitals["fetched_at_ist"] = liveQ.FetchedAtIST
		if len(liveQ.Intraday) > 0 {
			intraday = liveQ.Intraday
		}
		// On-flight intraday anchor shift when live price moves off last stored forecast base_close
		if bc, ok := forecastMeta["base_close"].(float64); ok && bc > 0 {
			delta := liveQ.LivePrice - bc
			if math.Abs(delta) >= 0.02 {
				shiftForecastMap(forecasts, delta)
				shiftHorizonForecasts(horizonForecasts, delta)
				onlineState["intraday_anchor_shift_inr"] = math.Round(delta*100) / 100
			}
		}
		liveMeta = map[string]any{
			"live":            true,
			"source":          liveQ.Source,
			"market_time_ist": liveQ.MarketTime,
			"fetched_at_ist":  liveQ.FetchedAtIST,
		}
	}
	peerSpreads := rawSnap["peer_spreads"]
	if peerSpreads == nil {
		peerSpreads = snapshot["peer_spreads"]
	}
	if peerSpreads == nil {
		peerSpreads = map[string]any{"peers": []any{}}
	}

	top3 := forecastMeta["top_3candle_matches"]
	if top3 == nil {
		top3 = []any{}
	}

	s.mu.Lock()
	refreshCopy := s.refresh
	s.mu.Unlock()

	c.JSON(http.StatusOK, gin.H{
		"vitals":              vitals,
		"live_meta":           liveMeta,
		"anomaly":             anomaly,
		"history":             bars,
		"intraday":            intraday,
		"anomaly_markers":     anomalyMarkers,
		"forecasts":           forecasts,
		"horizon_forecasts":   horizonForecasts,
		"forecast_meta":       forecastMeta,
		"online_correction":   onlineState,
		"top_3candle_matches": top3,
		"peer_spreads":        peerSpreads,
		"news_feed":           newsFeed,
		"backtest_metrics":    metrics,
		"refresh_state":       refreshCopy,
	})
}

func readJSONMap(path string) map[string]any {
	out := map[string]any{}
	raw, err := os.ReadFile(path)
	if err != nil {
		return out
	}
	_ = json.Unmarshal(raw, &out)
	return out
}

func sliceLastBars(v any, limit int) []any {
	arr, ok := v.([]any)
	if !ok {
		return []any{}
	}
	if len(arr) <= limit {
		return arr
	}
	return arr[len(arr)-limit:]
}

func queryLatestSnapshot(db *sql.DB, ticker string) map[string]any {
	out := map[string]any{}
	row := db.QueryRow(`
		SELECT as_of_date, close_price, day_change_pct, volume_ratio, delivery_pct,
		       vwap, week52_high, week52_low, rsi_14, macd, adx_14, india_vix,
		       pe_ratio, pb_ratio, roe, market_cap, debt_to_equity, dividend_yield,
		       fundamentals_json, peer_spreads_json
		FROM telemetry_snapshots
		WHERE ticker = ?
		ORDER BY id DESC LIMIT 1
	`, ticker)

	var asOf sql.NullString
	var closeP, dayChg, volR, deliv, vwap, w52H, w52L sql.NullFloat64
	var rsi, macd, adx, vix, pe, pb, roe, mcap, dte, divY sql.NullFloat64
	var fundJSON, peerJSON sql.NullString

	err := row.Scan(
		&asOf, &closeP, &dayChg, &volR, &deliv, &vwap, &w52H, &w52L,
		&rsi, &macd, &adx, &vix, &pe, &pb, &roe, &mcap, &dte, &divY,
		&fundJSON, &peerJSON,
	)
	if err != nil {
		return out
	}

	out["as_of_date"] = nullStrVal(asOf)
	out["close_price"] = nullFloatVal(closeP)
	out["day_change_pct"] = nullFloatVal(dayChg)
	out["volume_ratio"] = nullFloatVal(volR)
	out["delivery_pct"] = nullFloatVal(deliv)
	out["vwap"] = nullFloatVal(vwap)
	out["week52_high"] = nullFloatVal(w52H)
	out["week52_low"] = nullFloatVal(w52L)
	out["rsi_14"] = nullFloatVal(rsi)
	out["macd"] = nullFloatVal(macd)
	out["adx_14"] = nullFloatVal(adx)
	out["india_vix"] = nullFloatVal(vix)
	out["pe_ratio"] = nullFloatVal(pe)
	out["pb_ratio"] = nullFloatVal(pb)
	out["roe"] = nullFloatVal(roe)
	out["market_cap"] = nullFloatVal(mcap)
	out["debt_to_equity"] = nullFloatVal(dte)
	out["dividend_yield"] = nullFloatVal(divY)

	if fundJSON.Valid {
		var m map[string]any
		if json.Unmarshal([]byte(fundJSON.String), &m) == nil {
			out["fundamentals"] = m
		}
	}
	if peerJSON.Valid {
		var m map[string]any
		if json.Unmarshal([]byte(peerJSON.String), &m) == nil {
			out["peer_spreads"] = m
		}
	}
	return out
}

func queryLatestAnomaly(db *sql.DB, ticker string) map[string]any {
	fallback := map[string]any{
		"regime":                "CALM",
		"anomaly_score":         0.0,
		"is_anomaly_shock":      false,
		"unexplained_shock":     false,
		"kill_switch_triggered": false,
		"kill_switch_status":    "NOMINAL",
		"rolling_mae_inr":       0.0,
		"mae_threshold_inr":     0.0,
	}

	row := db.QueryRow(`
		SELECT as_of_date, regime, regime_id, anomaly_score, is_anomaly_shock,
		       unexplained_shock, kill_switch_triggered, rolling_mae_inr, mae_threshold_inr
		FROM anomaly_logs
		WHERE ticker = ?
		ORDER BY id DESC LIMIT 1
	`, ticker)

	var asOf, regime sql.NullString
	var regimeID, isShock, unexp, killSw sql.NullInt64
	var anomScore, rollMAE, threshMAE sql.NullFloat64

	err := row.Scan(&asOf, &regime, &regimeID, &anomScore, &isShock, &unexp, &killSw, &rollMAE, &threshMAE)
	if err != nil {
		return fallback
	}

	ks := killSw.Valid && killSw.Int64 != 0
	status := "NOMINAL"
	if ks {
		status = "HIGH_UNCERTAINTY"
	}

	return map[string]any{
		"as_of_date":            nullStrVal(asOf),
		"regime":                nullStrVal(regime),
		"regime_id":             regimeID.Int64,
		"anomaly_score":         nullFloatVal(anomScore),
		"is_anomaly_shock":      isShock.Valid && isShock.Int64 != 0,
		"unexplained_shock":     unexp.Valid && unexp.Int64 != 0,
		"kill_switch_triggered": ks,
		"kill_switch_status":    status,
		"rolling_mae_inr":       nullFloatVal(rollMAE),
		"mae_threshold_inr":     nullFloatVal(threshMAE),
	}
}

func queryLatestForecasts(db *sql.DB, ticker string) (map[string][]map[string]any, map[string]any) {
	models := map[string][]map[string]any{}
	meta := map[string]any{}

	var runID, createdAt, asOf, metaJSON sql.NullString
	var baseClose sql.NullFloat64
	err := db.QueryRow(`
		SELECT run_id, created_at, as_of_date, base_close, metadata_json
		FROM price_forecasts
		WHERE ticker = ?
		ORDER BY id DESC LIMIT 1
	`, ticker).Scan(&runID, &createdAt, &asOf, &baseClose, &metaJSON)
	if err != nil || !runID.Valid {
		return models, meta
	}

	rows, err := db.Query(`
		SELECT model_name, horizon_step, target_date,
		       pred_open, pred_high, pred_low, pred_close,
		       band_q10, band_q50, band_q90
		FROM price_forecasts
		WHERE ticker = ? AND run_id = ?
		ORDER BY model_name, horizon_step ASC
	`, ticker, runID.String)
	if err != nil {
		return models, meta
	}
	defer rows.Close()

	for rows.Next() {
		var mName, tDate string
		var step int
		var o, h, l, cl, q10, q50, q90 float64
		if scanErr := rows.Scan(&mName, &step, &tDate, &o, &h, &l, &cl, &q10, &q50, &q90); scanErr != nil {
			continue
		}
		models[mName] = append(models[mName], map[string]any{
			"horizon_step": step,
			"target_date":  tDate,
			"open":         o,
			"high":         h,
			"low":          l,
			"close":        cl,
			"q10":          q10,
			"q50":          q50,
			"q90":          q90,
		})
	}

	if metaJSON.Valid {
		_ = json.Unmarshal([]byte(metaJSON.String), &meta)
	}
	meta["run_id"] = runID.String
	meta["created_at"] = nullStrVal(createdAt)
	meta["as_of_date"] = nullStrVal(asOf)
	meta["base_close"] = nullFloatVal(baseClose)
	return models, meta
}

func queryRecentNews(db *sql.DB, limit int) []map[string]any {
	out := []map[string]any{}
	rows, err := db.Query(`
		SELECT published_ist, trading_date, source, ticker, title, url,
		       sentiment_score, sentiment_label, max_abs_sentiment,
		       is_earnings, is_capex_budget, is_ofs_stake, is_rbi_rates, is_order_win
		FROM news_events
		ORDER BY published_ist DESC
		LIMIT ?
	`, limit)
	if err != nil {
		return out
	}
	defer rows.Close()

	for rows.Next() {
		var pub, tDate, src, tk, title, url, label string
		var score, maxAbs float64
		var e1, e2, e3, e4, e5 int
		if scanErr := rows.Scan(&pub, &tDate, &src, &tk, &title, &url, &score, &label, &maxAbs, &e1, &e2, &e3, &e4, &e5); scanErr != nil {
			continue
		}
		out = append(out, map[string]any{
			"published_ist":     pub,
			"trading_date":      tDate,
			"source":            src,
			"ticker":            tk,
			"title":             title,
			"url":               url,
			"sentiment_score":   score,
			"sentiment_label":   label,
			"max_abs_sentiment": maxAbs,
			"is_earnings":       e1,
			"is_capex_budget":   e2,
			"is_ofs_stake":      e3,
			"is_rbi_rates":      e4,
			"is_order_win":      e5,
		})
	}
	return out
}

func buildVitals(ticker string, bars []any, snapshot map[string]any, rawSnap map[string]any) map[string]any {
	latestBar := map[string]any{}
	prevBar := map[string]any{}
	if len(bars) >= 1 {
		if m, ok := bars[len(bars)-1].(map[string]any); ok {
			latestBar = m
		}
	}
	if len(bars) >= 2 {
		if m, ok := bars[len(bars)-2].(map[string]any); ok {
			prevBar = m
		}
	}

	fundamentals := map[string]any{}
	if m, ok := rawSnap["fundamentals"].(map[string]any); ok {
		fundamentals = m
	}
	nsePart := map[string]any{}
	if m, ok := rawSnap["nse_participation"].(map[string]any); ok {
		nsePart = m
	}

	dayChg := firstNonNil(snapshot["day_change_pct"], rawSnap["day_change_pct"])
	if lc, ok1 := latestBar["close"].(float64); ok1 {
		if pc, ok2 := prevBar["close"].(float64); ok2 && pc > 0 {
			dayChg = float64(int((lc/pc-1.0)*10000.0+0.5)) / 100.0
		}
	}

	return map[string]any{
		"ticker":                      ticker,
		"as_of_date":                  firstNonNil(latestBar["date"], snapshot["as_of_date"], rawSnap["as_of_date"]),
		"close_price":                 firstNonNil(latestBar["close"], snapshot["close_price"], rawSnap["close_price"]),
		"day_change_pct":              dayChg,
		"rsi_14":                      latestBar["rsi_14"],
		"macd":                        latestBar["macd"],
		"adx_14":                      latestBar["adx_14"],
		"volume_ratio":                firstNonNil(latestBar["vol_ratio_20"], snapshot["volume_ratio"]),
		"delivery_pct":                firstNonNil(nsePart["delivery_pct"], snapshot["delivery_pct"]),
		"delivery_source":             firstNonNil(nsePart["source"], "fallback"),
		"vwap":                        firstNonNil(nsePart["vwap"], snapshot["vwap"]),
		"week52_high":                 firstNonNil(nsePart["week52_high"], snapshot["week52_high"]),
		"week52_low":                  firstNonNil(nsePart["week52_low"], snapshot["week52_low"]),
		"pct_from_52w_high":           nsePart["pct_from_52w_high"],
		"india_vix":                   firstNonNil(latestBar["india_vix"], snapshot["india_vix"]),
		"pe_ratio":                    firstNonNil(fundamentals["pe_ratio"], snapshot["pe_ratio"]),
		"pb_ratio":                    firstNonNil(fundamentals["pb_ratio"], snapshot["pb_ratio"]),
		"roe":                         firstNonNil(fundamentals["roe"], snapshot["roe"]),
		"market_cap":                  firstNonNil(fundamentals["market_cap"], snapshot["market_cap"]),
		"debt_to_equity":              firstNonNil(fundamentals["debt_to_equity"], snapshot["debt_to_equity"]),
		"dividend_yield":              firstNonNil(fundamentals["dividend_yield"], snapshot["dividend_yield"]),
		"net_profit_margin_pct":       fundamentals["net_profit_margin_pct"],
		"finance_cost_to_revenue_pct": fundamentals["finance_cost_to_revenue_pct"],
		"latest_quarter":              fundamentals["latest_quarter"],
	}
}

func firstNonNil(vals ...any) any {
	for _, v := range vals {
		if v != nil {
			return v
		}
	}
	return nil
}

func queryOnlineLedger(db *sql.DB, ticker string, limit int) ([]map[string]any, map[string]any) {
	rowsOut := []map[string]any{}
	stats := map[string]any{"stored_forecasts": 0, "reconciled_rows": 0}

	var nStored, nRec int
	_ = db.QueryRow(`SELECT COUNT(*) FROM price_forecasts WHERE ticker = ?`, ticker).Scan(&nStored)
	_ = db.QueryRow(`SELECT COUNT(*) FROM forecast_reconciliations WHERE ticker = ?`, ticker).Scan(&nRec)
	stats["stored_forecasts"] = nStored
	stats["reconciled_rows"] = nRec

	rows, err := db.Query(`
		SELECT as_of_date, target_date, horizon_step, pred_close, actual_close,
		       error_inr, abs_error_inr, in_band_10_90, direction_hit
		FROM forecast_reconciliations
		WHERE ticker = ? AND model_name = 'ensemble'
		ORDER BY target_date DESC, horizon_step ASC
		LIMIT ?
	`, ticker, limit)
	if err != nil {
		return rowsOut, stats
	}
	defer rows.Close()

	for rows.Next() {
		var asOf, tDate string
		var step, inBand, dirHit int
		var predC, actC, errINR, absErr float64
		if scanErr := rows.Scan(&asOf, &tDate, &step, &predC, &actC, &errINR, &absErr, &inBand, &dirHit); scanErr != nil {
			continue
		}
		rowsOut = append(rowsOut, map[string]any{
			"as_of_date":    asOf,
			"target_date":   tDate,
			"horizon_step":  step,
			"pred_close":    predC,
			"actual_close":  actC,
			"error_inr":     errINR,
			"abs_error_inr": absErr,
			"in_band_10_90": inBand != 0,
			"direction_hit": dirHit != 0,
		})
	}
	return rowsOut, stats
}

func shiftStep(step map[string]any, delta float64) {
	for _, k := range []string{"open", "high", "low", "close", "q10", "q50", "q90"} {
		if v, ok := step[k].(float64); ok {
			step[k] = math.Round(math.Max(0.05, v+delta)*100) / 100
		}
	}
}

func shiftForecastMap(forecasts map[string][]map[string]any, delta float64) {
	for _, steps := range forecasts {
		for i, st := range steps {
			// Decay intraday shift gently across horizons
			w := math.Max(0.35, 1.0-0.12*float64(i))
			shiftStep(st, delta*w)
		}
	}
}

func shiftHorizonForecasts(hf map[string]any, delta float64) {
	for _, k := range []string{"1D", "1W", "1M", "3M", "6M", "1Y"} {
		arr, ok := hf[k].([]any)
		if !ok {
			continue
		}
		for i, item := range arr {
			st, ok := item.(map[string]any)
			if !ok {
				continue
			}
			w := math.Max(0.20, math.Exp(-0.15*float64(i)))
			shiftStep(st, delta*w)
		}
	}
}

func nullStrVal(s sql.NullString) any {
	if !s.Valid {
		return nil
	}
	return s.String
}

func nullFloatVal(f sql.NullFloat64) any {
	if !f.Valid {
		return nil
	}
	return f.Float64
}
