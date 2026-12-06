"""SQLite telemetry persistence layer (data/telemetry.db)."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from src.config import DB_PATH


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS telemetry_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    ticker TEXT NOT NULL,
    as_of_date TEXT NOT NULL,
    close_price REAL,
    day_change_pct REAL,
    volume_ratio REAL,
    delivery_pct REAL,
    vwap REAL,
    week52_high REAL,
    week52_low REAL,
    rsi_14 REAL,
    macd REAL,
    adx_14 REAL,
    india_vix REAL,
    pe_ratio REAL,
    pb_ratio REAL,
    roe REAL,
    market_cap REAL,
    debt_to_equity REAL,
    dividend_yield REAL,
    fundamentals_json TEXT,
    peer_spreads_json TEXT,
    raw_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_snapshots_ticker_created
    ON telemetry_snapshots (ticker, created_at DESC);

CREATE TABLE IF NOT EXISTS news_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    published_ist TEXT NOT NULL,
    trading_date TEXT NOT NULL,
    source TEXT NOT NULL,
    ticker TEXT NOT NULL,
    title TEXT NOT NULL,
    url TEXT,
    sentiment_score REAL NOT NULL,
    sentiment_label TEXT NOT NULL,
    max_abs_sentiment REAL NOT NULL,
    is_earnings INTEGER NOT NULL DEFAULT 0,
    is_capex_budget INTEGER NOT NULL DEFAULT 0,
    is_ofs_stake INTEGER NOT NULL DEFAULT 0,
    is_rbi_rates INTEGER NOT NULL DEFAULT 0,
    is_order_win INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    UNIQUE(title, source)
);

CREATE INDEX IF NOT EXISTS idx_news_trading_date
    ON news_events (trading_date DESC, published_ist DESC);

CREATE TABLE IF NOT EXISTS anomaly_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    ticker TEXT NOT NULL,
    as_of_date TEXT NOT NULL,
    regime TEXT NOT NULL,
    regime_id INTEGER,
    anomaly_score REAL,
    is_anomaly_shock INTEGER NOT NULL DEFAULT 0,
    unexplained_shock INTEGER NOT NULL DEFAULT 0,
    kill_switch_triggered INTEGER NOT NULL DEFAULT 0,
    rolling_mae_inr REAL,
    mae_threshold_inr REAL,
    details_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_anomaly_ticker_created
    ON anomaly_logs (ticker, created_at DESC);

CREATE TABLE IF NOT EXISTS price_forecasts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    ticker TEXT NOT NULL,
    as_of_date TEXT NOT NULL,
    model_name TEXT NOT NULL,
    horizon_step INTEGER NOT NULL,
    target_date TEXT NOT NULL,
    base_close REAL NOT NULL,
    pred_open REAL NOT NULL,
    pred_high REAL NOT NULL,
    pred_low REAL NOT NULL,
    pred_close REAL NOT NULL,
    band_q10 REAL NOT NULL,
    band_q50 REAL NOT NULL,
    band_q90 REAL NOT NULL,
    metadata_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_forecasts_ticker_run
    ON price_forecasts (ticker, created_at DESC, model_name, horizon_step);

CREATE TABLE IF NOT EXISTS forecast_reconciliations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reconciled_at TEXT NOT NULL,
    forecast_id INTEGER NOT NULL UNIQUE,
    ticker TEXT NOT NULL,
    as_of_date TEXT NOT NULL,
    model_name TEXT NOT NULL,
    horizon_step INTEGER NOT NULL,
    target_date TEXT NOT NULL,
    base_close REAL NOT NULL,
    pred_close REAL NOT NULL,
    actual_close REAL NOT NULL,
    error_inr REAL NOT NULL,
    abs_error_inr REAL NOT NULL,
    error_pct REAL NOT NULL,
    in_band_10_90 INTEGER NOT NULL,
    direction_hit INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_recon_ticker_target
    ON forecast_reconciliations (ticker, target_date DESC, model_name);

CREATE TABLE IF NOT EXISTS online_correction_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    ticker TEXT NOT NULL,
    as_of_date TEXT NOT NULL,
    n_reconciled INTEGER NOT NULL,
    recent_mae_inr REAL NOT NULL,
    recent_band_cov_pct REAL NOT NULL,
    band_scale REAL NOT NULL,
    bias_deltas_json TEXT NOT NULL,
    adjusted_weights_json TEXT NOT NULL,
    details_json TEXT
);
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        f = float(v)
        if f != f or f in (float("inf"), float("-inf")):
            return None
        return f
    except Exception:
        return None


class TelemetryDB:
    """SQLite wrapper for telemetry snapshots, news events, anomaly logs, and forecasts."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def insert_snapshot(self, payload: Dict[str, Any]) -> int:
        now = _utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO telemetry_snapshots (
                    created_at, ticker, as_of_date, close_price, day_change_pct,
                    volume_ratio, delivery_pct, vwap, week52_high, week52_low,
                    rsi_14, macd, adx_14, india_vix, pe_ratio, pb_ratio, roe,
                    market_cap, debt_to_equity, dividend_yield,
                    fundamentals_json, peer_spreads_json, raw_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    str(payload.get("ticker", "IRFC.NS")),
                    str(payload.get("as_of_date", "")),
                    _safe_float(payload.get("close_price")),
                    _safe_float(payload.get("day_change_pct")),
                    _safe_float(payload.get("volume_ratio")),
                    _safe_float(payload.get("delivery_pct")),
                    _safe_float(payload.get("vwap")),
                    _safe_float(payload.get("week52_high")),
                    _safe_float(payload.get("week52_low")),
                    _safe_float(payload.get("rsi_14")),
                    _safe_float(payload.get("macd")),
                    _safe_float(payload.get("adx_14")),
                    _safe_float(payload.get("india_vix")),
                    _safe_float(payload.get("pe_ratio")),
                    _safe_float(payload.get("pb_ratio")),
                    _safe_float(payload.get("roe")),
                    _safe_float(payload.get("market_cap")),
                    _safe_float(payload.get("debt_to_equity")),
                    _safe_float(payload.get("dividend_yield")),
                    json.dumps(payload.get("fundamentals", {}), default=str),
                    json.dumps(payload.get("peer_spreads", {}), default=str),
                    json.dumps(payload, default=str),
                ),
            )
            return int(cur.lastrowid)

    def upsert_news_events(self, records: Iterable[Dict[str, Any]]) -> int:
        now = _utc_now_iso()
        rows = []
        for r in records:
            title = str(r.get("title", "")).strip()
            if not title:
                continue
            rows.append(
                (
                    str(r.get("published_ist", "")),
                    str(r.get("trading_date", "")),
                    str(r.get("source", "unknown")),
                    str(r.get("ticker", "IRFC.NS")),
                    title,
                    str(r.get("url", "")),
                    float(r.get("sentiment_score", 0.0)),
                    str(r.get("sentiment_label", "neutral")),
                    float(r.get("max_abs_sentiment", abs(float(r.get("sentiment_score", 0.0))))),
                    int(bool(r.get("is_earnings", 0))),
                    int(bool(r.get("is_capex_budget", 0))),
                    int(bool(r.get("is_ofs_stake", 0))),
                    int(bool(r.get("is_rbi_rates", 0))),
                    int(bool(r.get("is_order_win", 0))),
                    now,
                )
            )
        if not rows:
            return 0
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO news_events (
                    published_ist, trading_date, source, ticker, title, url,
                    sentiment_score, sentiment_label, max_abs_sentiment,
                    is_earnings, is_capex_budget, is_ofs_stake, is_rbi_rates, is_order_win,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(title, source) DO UPDATE SET
                    sentiment_score=excluded.sentiment_score,
                    sentiment_label=excluded.sentiment_label,
                    max_abs_sentiment=excluded.max_abs_sentiment,
                    trading_date=excluded.trading_date
                """,
                rows,
            )
        return len(rows)

    def insert_anomaly_log(self, payload: Dict[str, Any]) -> int:
        now = _utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO anomaly_logs (
                    created_at, ticker, as_of_date, regime, regime_id,
                    anomaly_score, is_anomaly_shock, unexplained_shock,
                    kill_switch_triggered, rolling_mae_inr, mae_threshold_inr,
                    details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    str(payload.get("ticker", "IRFC.NS")),
                    str(payload.get("as_of_date", "")),
                    str(payload.get("regime", "CALM")),
                    payload.get("regime_id"),
                    _safe_float(payload.get("anomaly_score")),
                    int(bool(payload.get("is_anomaly_shock", False))),
                    int(bool(payload.get("unexplained_shock", False))),
                    int(bool(payload.get("kill_switch_triggered", False))),
                    _safe_float(payload.get("rolling_mae_inr")),
                    _safe_float(payload.get("mae_threshold_inr")),
                    json.dumps(payload, default=str),
                ),
            )
            return int(cur.lastrowid)

    def insert_price_forecasts(
        self,
        run_id: str,
        ticker: str,
        as_of_date: str,
        base_close: float,
        forecasts_by_model: Dict[str, List[Dict[str, Any]]],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> int:
        now = _utc_now_iso()
        meta_str = json.dumps(metadata or {}, default=str)
        rows = []
        for model_name, steps in forecasts_by_model.items():
            for step in steps:
                rows.append(
                    (
                        run_id,
                        now,
                        ticker,
                        as_of_date,
                        model_name,
                        int(step["horizon_step"]),
                        str(step["target_date"]),
                        float(base_close),
                        float(step["open"]),
                        float(step["high"]),
                        float(step["low"]),
                        float(step["close"]),
                        float(step["q10"]),
                        float(step["q50"]),
                        float(step["q90"]),
                        meta_str,
                    )
                )
        if not rows:
            return 0
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO price_forecasts (
                    run_id, created_at, ticker, as_of_date, model_name,
                    horizon_step, target_date, base_close,
                    pred_open, pred_high, pred_low, pred_close,
                    band_q10, band_q50, band_q90, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)

    def get_latest_snapshot(self, ticker: str = "IRFC.NS") -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM telemetry_snapshots WHERE ticker = ? ORDER BY id DESC LIMIT 1",
                (ticker,),
            ).fetchone()
            if row is None:
                return None
            d = dict(row)
            for k in ("fundamentals_json", "peer_spreads_json", "raw_json"):
                if d.get(k):
                    try:
                        d[k.replace("_json", "")] = json.loads(d[k])
                    except Exception:
                        pass
            return d

    def get_latest_anomaly(self, ticker: str = "IRFC.NS") -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM anomaly_logs WHERE ticker = ? ORDER BY id DESC LIMIT 1",
                (ticker,),
            ).fetchone()
            if row is None:
                return None
            d = dict(row)
            if d.get("details_json"):
                try:
                    d["details"] = json.loads(d["details_json"])
                except Exception:
                    pass
            return d

    def get_latest_forecasts(self, ticker: str = "IRFC.NS") -> Dict[str, Any]:
        with self._connect() as conn:
            latest = conn.execute(
                "SELECT run_id, created_at, as_of_date, base_close, metadata_json "
                "FROM price_forecasts WHERE ticker = ? ORDER BY id DESC LIMIT 1",
                (ticker,),
            ).fetchone()
            if latest is None:
                return {"run_id": None, "models": {}}
            rows = conn.execute(
                """
                SELECT * FROM price_forecasts
                WHERE ticker = ? AND run_id = ?
                ORDER BY model_name, horizon_step ASC
                """,
                (ticker, latest["run_id"]),
            ).fetchall()
        models: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            models.setdefault(r["model_name"], []).append(
                {
                    "horizon_step": r["horizon_step"],
                    "target_date": r["target_date"],
                    "open": r["pred_open"],
                    "high": r["pred_high"],
                    "low": r["pred_low"],
                    "close": r["pred_close"],
                    "q10": r["band_q10"],
                    "q50": r["band_q50"],
                    "q90": r["band_q90"],
                }
            )
        meta = {}
        if latest["metadata_json"]:
            try:
                meta = json.loads(latest["metadata_json"])
            except Exception:
                pass
        return {
            "run_id": latest["run_id"],
            "created_at": latest["created_at"],
            "as_of_date": latest["as_of_date"],
            "base_close": latest["base_close"],
            "models": models,
            "metadata": meta,
        }

    def get_recent_news(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT published_ist, trading_date, source, ticker, title, url,
                       sentiment_score, sentiment_label, max_abs_sentiment,
                       is_earnings, is_capex_budget, is_ofs_stake, is_rbi_rates, is_order_win
                FROM news_events
                ORDER BY published_ist DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_unreconciled_forecasts(self, ticker: str = "IRFC.NS", max_target_date: str = "") -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT pf.*
                FROM price_forecasts pf
                LEFT JOIN forecast_reconciliations fr ON fr.forecast_id = pf.id
                WHERE pf.ticker = ? AND fr.id IS NULL AND pf.target_date <= ?
                ORDER BY pf.target_date ASC, pf.id ASC
                """,
                (ticker, max_target_date),
            ).fetchall()
            return [dict(r) for r in rows]

    def insert_reconciliations(self, records: Iterable[Dict[str, Any]]) -> int:
        now = _utc_now_iso()
        rows = []
        for r in records:
            rows.append(
                (
                    now,
                    int(r["forecast_id"]),
                    str(r["ticker"]),
                    str(r["as_of_date"]),
                    str(r["model_name"]),
                    int(r["horizon_step"]),
                    str(r["target_date"]),
                    float(r["base_close"]),
                    float(r["pred_close"]),
                    float(r["actual_close"]),
                    float(r["error_inr"]),
                    float(r["abs_error_inr"]),
                    float(r["error_pct"]),
                    int(bool(r["in_band_10_90"])),
                    int(bool(r["direction_hit"])),
                )
            )
        if not rows:
            return 0
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR IGNORE INTO forecast_reconciliations (
                    reconciled_at, forecast_id, ticker, as_of_date, model_name,
                    horizon_step, target_date, base_close, pred_close, actual_close,
                    error_inr, abs_error_inr, error_pct, in_band_10_90, direction_hit
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)

    def get_recent_reconciliations(self, ticker: str = "IRFC.NS", limit: int = 120) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM forecast_reconciliations
                WHERE ticker = ?
                ORDER BY target_date DESC, id DESC
                LIMIT ?
                """,
                (ticker, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def insert_online_correction(self, payload: Dict[str, Any]) -> int:
        now = _utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO online_correction_logs (
                    created_at, ticker, as_of_date, n_reconciled,
                    recent_mae_inr, recent_band_cov_pct, band_scale,
                    bias_deltas_json, adjusted_weights_json, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    str(payload.get("ticker", "IRFC.NS")),
                    str(payload.get("as_of_date", "")),
                    int(payload.get("n_reconciled", 0)),
                    float(payload.get("recent_mae_inr", 0.0)),
                    float(payload.get("recent_band_cov_pct", 80.0)),
                    float(payload.get("band_scale", 1.0)),
                    json.dumps(payload.get("bias_deltas", {})),
                    json.dumps(payload.get("adjusted_weights", {})),
                    json.dumps(payload, default=str),
                ),
            )
            return int(cur.lastrowid)

    def table_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        with self._connect() as conn:
            for tbl in (
                "telemetry_snapshots",
                "news_events",
                "anomaly_logs",
                "price_forecasts",
                "forecast_reconciliations",
                "online_correction_logs",
            ):
                counts[tbl] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
        return counts
