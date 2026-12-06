"""End-to-end verification tests: zero leakage, zero NaNs, valid OHLC bounds, SQLite, FastAPI."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import socket
import subprocess
import time

import httpx
import numpy as np
import pandas as pd
import pytest

from src.config import FEATURE_COLUMNS, PRIMARY_TICKER, ROOT_DIR, reconstruct_ohlc_step
from src.curate.build_dataset import (
    BASKET_DATASET_PATH,
    IRFC_DATASET_PATH,
    IRFC_LATEST_FEATURES_PATH,
    target_columns,
)
from src.curate.curate_news import align_ist_to_trading_date
from src.models.ensemble import LATEST_FORECAST_CSV
from src.storage.telemetry_db import TelemetryDB
from src.train.splits import compute_chronological_split


def test_ist_post_330pm_news_zero_leakage() -> None:
    """News published strictly after 15:30 IST MUST map to the NEXT trading day."""
    trading_cal = [
        date(2025, 1, 6),  # Mon
        date(2025, 1, 7),  # Tue
        date(2025, 1, 8),  # Wed
        date(2025, 1, 9),  # Thu
        date(2025, 1, 10), # Fri
        date(2025, 1, 13), # Mon
    ]
    # Before market close (14:15 IST Mon) -> same day Mon
    assert align_ist_to_trading_date("2025-01-06T14:15:00+05:30", trading_cal) == date(2025, 1, 6)
    # Exactly 15:30:00 IST -> same day
    assert align_ist_to_trading_date("2025-01-06T15:30:00+05:30", trading_cal) == date(2025, 1, 6)
    # 1 minute after close (15:31 IST Mon) -> strictly NEXT trading day Tue
    assert align_ist_to_trading_date("2025-01-06T15:31:00+05:30", trading_cal) == date(2025, 1, 7)
    # Friday evening (18:00 IST Fri) -> Monday
    assert align_ist_to_trading_date("2025-01-10T18:00:00+05:30", trading_cal) == date(2025, 1, 13)
    # Saturday morning -> Monday
    assert align_ist_to_trading_date("2025-01-11T10:00:00+05:30", trading_cal) == date(2025, 1, 13)


def test_ohlc_reconstruction_invariants() -> None:
    """Reconstructed candles must always satisfy Low <= min(O, C) and High >= max(O, C) and q10 <= q50 <= q90."""
    # Intentionally pass crossed/corrupted raw deltas to test hard enforcement
    c = reconstruct_ohlc_step(
        base_close=150.0,
        d_open=0.03,
        d_high=-0.02,  # corrupted high < open
        d_low=0.05,    # corrupted low > close
        d_close=-0.01,
        d_q10=0.04,    # corrupted inverted quantiles
        d_q50=-0.02,
        d_q90=-0.05,
    )
    assert c["open"] > 0 and c["high"] > 0 and c["low"] > 0 and c["close"] > 0
    assert c["low"] <= min(c["open"], c["close"])
    assert c["high"] >= max(c["open"], c["close"])
    assert c["q10"] <= c["q50"] <= c["q90"]
    assert c["q10"] <= c["close"] <= c["q90"]


def test_curated_datasets_zero_nans_and_embargoed_splits() -> None:
    """Verify curated datasets are 100% NaN-free and chronological splits have zero target overlap."""
    assert BASKET_DATASET_PATH.exists(), "basket_dataset.parquet missing"
    assert IRFC_DATASET_PATH.exists(), "irfc_dataset.parquet missing"
    assert IRFC_LATEST_FEATURES_PATH.exists(), "irfc_latest_features.parquet missing"

    basket = pd.read_parquet(BASKET_DATASET_PATH)
    irfc = pd.read_parquet(IRFC_DATASET_PATH)
    latest = pd.read_parquet(IRFC_LATEST_FEATURES_PATH)
    t_cols = target_columns(5)

    assert len(basket) > 1000
    assert len(irfc) > 500
    assert not basket[FEATURE_COLUMNS + t_cols].isna().any().any()
    assert not irfc[FEATURE_COLUMNS + t_cols].isna().any().any()
    assert not latest[FEATURE_COLUMNS].isna().any().any()
    assert np.isfinite(irfc[FEATURE_COLUMNS + t_cols].to_numpy(dtype=np.float64)).all()

    split = compute_chronological_split(irfc, horizon=5)
    assert split.train_end_date < split.val_start_date
    assert split.val_end_date < split.test_start_date
    # Verify strict horizon embargo gap in trading days
    dates = pd.to_datetime(irfc["Date"]).sort_values().unique().tolist()
    assert dates.index(split.val_start_date) - dates.index(split.train_end_date) > 5
    assert dates.index(split.test_start_date) - dates.index(split.val_end_date) > 5


def test_latest_forecast_csv_valid_ohlc_bounds() -> None:
    """Verify generated latest_forecast.csv obeys strict INR OHLC & quantile bounds."""
    assert LATEST_FORECAST_CSV.exists(), "outputs/latest_forecast.csv missing"
    df = pd.read_csv(LATEST_FORECAST_CSV)
    assert len(df) >= 5
    for _, r in df.iterrows():
        assert r["pred_low_inr"] <= min(r["pred_open_inr"], r["pred_close_inr"]) + 1e-6
        assert r["pred_high_inr"] >= max(r["pred_open_inr"], r["pred_close_inr"]) - 1e-6
        assert r["band_q10_inr"] <= r["band_q50_inr"] + 1e-6
        assert r["band_q50_inr"] <= r["band_q90_inr"] + 1e-6
        assert r["pred_close_inr"] > 0


def test_sqlite_telemetry_persistence(tmp_path: Path) -> None:
    """Verify both temp DB round-trip and live data/telemetry.db populated tables."""
    temp_db = TelemetryDB(tmp_path / "test_telemetry.db")
    snap_id = temp_db.insert_snapshot(
        {"ticker": "IRFC.NS", "as_of_date": "2026-01-01", "close_price": 155.5, "day_change_pct": 1.2}
    )
    assert snap_id > 0
    assert temp_db.get_latest_snapshot("IRFC.NS")["close_price"] == pytest.approx(155.5)

    # Verify production DB populated by run-all
    prod_db = TelemetryDB()
    counts = prod_db.table_counts()
    assert counts["telemetry_snapshots"] >= 1
    assert counts["anomaly_logs"] >= 1
    assert counts["price_forecasts"] >= 5
    fc = prod_db.get_latest_forecasts(PRIMARY_TICKER)
    assert "ensemble" in fc["models"]
    assert len(fc["models"]["ensemble"]) >= 5


def test_online_reconciliation_and_on_flight_correction(tmp_path: Path) -> None:
    """Verify stored forecast ledger reconciles realized prices and produces bounded on-flight corrections."""
    from src.models.online_corrector import apply_on_flight_correction, compute_online_correction

    prod_db = TelemetryDB()
    counts = prod_db.table_counts()
    assert counts["price_forecasts"] >= 25
    assert counts["forecast_reconciliations"] >= 1
    assert counts["online_correction_logs"] >= 1

    base_w = {"lightgbm": 0.25, "seq_cnn_gru": 0.25, "chronos3": 0.25, "pattern_matcher": 0.25}
    state = compute_online_correction(PRIMARY_TICKER, base_w, as_of_date="2026-12-04", horizon=5, db=prod_db)
    assert state["status"] == "ACTIVE_CORRECTING"
    assert 0.80 <= state["band_scale"] <= 1.35
    assert abs(sum(state["adjusted_weights"].values()) - 1.0) < 0.01

    raw = np.zeros((5, 7), dtype=np.float64)
    raw[:, 4] = -0.02
    raw[:, 6] = 0.02
    corrected = apply_on_flight_correction(raw, state)
    assert corrected.shape == (5, 7)
    assert np.all(corrected[:, 4] < corrected[:, 3])
    assert np.all(corrected[:, 6] > corrected[:, 3])


def test_go_gin_web_routes() -> None:
    """Verify the Go/Gin telemetry backend serves /, /health, and /api/telemetry cleanly."""
    web_dir = ROOT_DIR / "src" / "web"
    bin_path = web_dir / "irfc-web"
    if not bin_path.exists():
        subprocess.run(["go", "build", "-o", str(bin_path), "."], cwd=str(web_dir), check=True)

    # Pick a free local port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    proc = subprocess.Popen(
        [str(bin_path), "--host", "127.0.0.1", "--port", str(port), "--root", str(ROOT_DIR)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        base_url = f"http://127.0.0.1:{port}"
        ready = False
        for _ in range(40):
            try:
                if httpx.get(f"{base_url}/health", timeout=1.0).status_code == 200:
                    ready = True
                    break
            except Exception:
                time.sleep(0.15)
        assert ready, "Go/Gin web server failed to start in time"

        r_home = httpx.get(f"{base_url}/", timeout=5.0)
        assert r_home.status_code == 200
        assert "IRFC.NS" in r_home.text
        assert "mainChart" in r_home.text

        r_api = httpx.get(f"{base_url}/api/telemetry", timeout=5.0)
        assert r_api.status_code == 200
        data = r_api.json()
        for key in ("vitals", "anomaly", "history", "forecasts", "peer_spreads", "news_feed", "backtest_metrics"):
            assert key in data, f"Missing key {key} in /api/telemetry response"
        assert len(data["history"]) > 20
        assert "ensemble" in data["forecasts"]
        assert len(data["forecasts"]["ensemble"]) >= 5
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
