# Dalal-LLM

End-to-end quantitative ML pipeline, SQLite telemetry store, and Go (Gin) + Plotly dark-mode pitwall dashboard for `IRFC.NS` (configurable for any NSE ticker).

## Architecture (Top-Down)
- `cli.py` / `run.sh` — Entrypoint orchestrating collection, curation, sequential 4 GB VRAM training/inference, out-of-sample backtesting, and the web server.
- `src/collect/` — Market OHLCV + 5D intraday (`yfinance`), NSE participation/fundamentals/peer-relativity sensors, and dated news/BSE filings (`feedparser`, BSE API, `yfinance`).
- `src/curate/` — IST post-3:30 PM next-trading-day causal alignment, FinBERT (`ProsusAI/finbert`, GPU FP16) scoring, and NaN-free direct multi-step feature/target builder.
- `src/storage/telemetry_db.py` — Persistent SQLite (`data/telemetry.db`) storing snapshots, news events, anomaly/regime logs, and multi-model INR forecasts.
- `src/train/` & `src/models/` — Fuzzy 3/5-candle Cosine+DTW pattern matcher, LightGBM multi-step OHLC + quantile regressor, PyTorch 1D-CNN + 2-layer GRU Seq2Seq model, Chronos-3 foundation wrapper, IsolationForest + 3-State HMM + Rolling MAE Kill-Switch guard, and validation inverse-error weighted ensemble.
- `src/evaluate/backtest.py` — Embargoed chronological out-of-sample evaluation (`outputs/metrics.json`, `outputs/backtest_report.png`).
- `src/web/` — Go + Gin backend (`main.go`, pure-Go SQLite via `modernc.org/sqlite`) + Plotly.js dark-mode observability dashboard (`http://localhost:8000`).

## Quick Start
```bash
# Run full pipeline end-to-end (collect -> curate -> train -> backtest -> predict)
./run.sh run-all

# Fast daily telemetry refresh + fresh 5-day prediction
./run.sh update

# Launch dark-mode telemetry dashboard at http://localhost:8000
./run.sh web

# Run verification suite
./run.sh test
```

## CLI Subcommands
```bash
.venv/bin/python cli.py collect
.venv/bin/python cli.py curate
.venv/bin/python cli.py train
.venv/bin/python cli.py backtest
.venv/bin/python cli.py predict --ticker IRFC.NS --horizon 5
.venv/bin/python cli.py web --port 8000
.venv/bin/python cli.py run-all
```
