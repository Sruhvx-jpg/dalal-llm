"""Strict out-of-sample price accuracy verification & guarded cost-aware strategy backtest."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_HORIZON,
    OUTPUTS_DIR,
    PRIMARY_TICKER,
    cleanup_gpu,
    reconstruct_ohlc_step,
)
from src.curate.build_dataset import IRFC_DATASET_PATH
from src.models.chronos_wrapper import predict_chronos_batch_origins
from src.models.ensemble import blend_deltas, load_ensemble_weights
from src.models.online_corrector import reconcile_stored_forecasts
from src.storage.telemetry_db import TelemetryDB
from src.train.splits import compute_chronological_split
from src.train.train_anomaly_guard import ANOMALY_GUARD_PATH
from src.train.train_lgbm import LGBM_ARTIFACT_PATH
from src.train.train_pattern_matcher import PATTERN_MODEL_PATH
from src.train.train_seq_model import predict_seq_batch

logger = logging.getLogger(__name__)

METRICS_JSON_PATH = OUTPUTS_DIR / "metrics.json"
BACKTEST_PNG_PATH = OUTPUTS_DIR / "backtest_report.png"

ROUND_TRIP_COST = 0.0020  # Realistic Indian cash-equity round-trip cost (~0.20%)


def _compute_metrics_from_deltas(
    pred_deltas: np.ndarray,
    actual_close_deltas: np.ndarray,
    base_closes: np.ndarray,
) -> Dict[str, Any]:
    """Compute INR MAE, RMSE, MAPE %, Directional Accuracy %, and 10th-90th Band Coverage %."""
    n_samples, horizon, _ = pred_deltas.shape
    per_horizon: Dict[str, Dict[str, float]] = {}

    all_mae, all_rmse, all_mape, all_dir, all_cov = [], [], [], [], []
    pred_close_inr_mat = np.zeros((n_samples, horizon), dtype=np.float64)
    q10_inr_mat = np.zeros((n_samples, horizon), dtype=np.float64)
    q90_inr_mat = np.zeros((n_samples, horizon), dtype=np.float64)
    actual_close_inr_mat = base_closes[:, None] * (1.0 + actual_close_deltas)

    for i in range(n_samples):
        bc = float(base_closes[i])
        for h in range(horizon):
            d = pred_deltas[i, h]
            c_rec = reconstruct_ohlc_step(bc, d[0], d[1], d[2], d[3], d[4], d[5], d[6])
            pred_close_inr_mat[i, h] = c_rec["close"]
            q10_inr_mat[i, h] = c_rec["q10"]
            q90_inr_mat[i, h] = c_rec["q90"]

    for h in range(horizon):
        y_true = actual_close_inr_mat[:, h]
        y_pred = pred_close_inr_mat[:, h]
        q10 = q10_inr_mat[:, h]
        q90 = q90_inr_mat[:, h]

        err = y_pred - y_true
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        mape = float(np.mean(np.abs(err) / np.maximum(y_true, 0.05)) * 100.0)

        true_dir = np.sign(y_true - base_closes)
        pred_dir = np.sign(y_pred - base_closes)
        dir_acc = float(np.mean(true_dir == pred_dir) * 100.0)

        cov = float(np.mean((y_true >= q10) & (y_true <= q90)) * 100.0)

        per_horizon[f"t+{h+1}"] = {
            "mae_inr": round(mae, 3),
            "rmse_inr": round(rmse, 3),
            "mape_pct": round(mape, 3),
            "directional_accuracy_pct": round(dir_acc, 2),
            "band_10_90_coverage_pct": round(cov, 2),
        }
        all_mae.append(mae)
        all_rmse.append(rmse)
        all_mape.append(mape)
        all_dir.append(dir_acc)
        all_cov.append(cov)

    return {
        "overall": {
            "mae_inr": round(float(np.mean(all_mae)), 3),
            "rmse_inr": round(float(np.mean(all_rmse)), 3),
            "mape_pct": round(float(np.mean(all_mape)), 3),
            "directional_accuracy_pct": round(float(np.mean(all_dir)), 2),
            "band_10_90_coverage_pct": round(float(np.mean(all_cov)), 2),
        },
        "per_horizon": per_horizon,
        "_pred_close_inr": pred_close_inr_mat,
        "_q10_inr": q10_inr_mat,
        "_q90_inr": q90_inr_mat,
        "_actual_close_inr": actual_close_inr_mat,
    }


def _cost_aware_strategy_check(
    test_df: pd.DataFrame,
    ens_deltas: np.ndarray,
    guard_hist: pd.DataFrame,
    mae_threshold_inr: float,
) -> Dict[str, Any]:
    """Long-only cash-equity sanity check net of 0.20% round-trip costs with Unknown-Value Guard active."""
    base_c = test_df["Close"].to_numpy(dtype=np.float64)
    actual_ret_1d = test_df["target_close_h1"].to_numpy(dtype=np.float64)
    pred_ret_1d = ens_deltas[:, 0, 3]
    pred_ret_3d = ens_deltas[:, min(2, ens_deltas.shape[1] - 1), 3]
    regimes = guard_hist["regime"].tolist()
    unexplained = guard_hist["unexplained_shock"].to_numpy(dtype=bool)

    # Track strictly causal rolling 10-day realized h=1 MAE for live kill-switch simulation
    realized_abs_err: List[float] = []
    pos = 0
    strat_eq = [1.0]
    bh_eq = [1.0]
    trades = 0
    guard_blocks = 0

    for i in range(len(test_df)):
        # Causal rolling MAE from strictly past completed days (i-10 .. i-1)
        rolling_mae = float(np.mean(realized_abs_err[-10:])) if len(realized_abs_err) >= 5 else 0.0
        kill_active = (rolling_mae > mae_threshold_inr) or bool(unexplained[i])
        panic = regimes[i] == "HIGH-VOL / PANIC"

        edge = 0.6 * pred_ret_1d[i] + 0.4 * (pred_ret_3d[i] / 3.0)
        desired_pos = 1 if edge > 0.0025 else 0
        if desired_pos == 1 and (kill_active or panic):
            desired_pos = 0
            guard_blocks += 1

        cost = 0.0
        if desired_pos != pos:
            cost = ROUND_TRIP_COST * 0.5  # Half round-trip per leg (entry + exit = 0.20%)
            trades += 1
        pos = desired_pos

        day_r = (pos * actual_ret_1d[i]) - cost
        strat_eq.append(strat_eq[-1] * (1.0 + day_r))
        bh_eq.append(bh_eq[-1] * (1.0 + actual_ret_1d[i]))

        # Record realized absolute error after day i+1 closes
        realized_abs_err.append(abs((pred_ret_1d[i] - actual_ret_1d[i]) * base_c[i]))

    strat_arr = np.array(strat_eq[1:], dtype=np.float64)
    bh_arr = np.array(bh_eq[1:], dtype=np.float64)
    strat_rets = np.diff(np.array(strat_eq)) / np.array(strat_eq[:-1])

    def _max_dd(eq: np.ndarray) -> float:
        peak = np.maximum.accumulate(eq)
        dd = (eq / np.maximum(peak, 1e-8) - 1.0)
        return float(np.min(dd) * 100.0)

    sharpe = (
        float((np.mean(strat_rets) / np.std(strat_rets)) * np.sqrt(252))
        if np.std(strat_rets) > 1e-8
        else 0.0
    )

    return {
        "round_trip_cost_pct": round(ROUND_TRIP_COST * 100.0, 2),
        "strategy_total_return_pct": round((strat_arr[-1] - 1.0) * 100.0, 2),
        "buy_hold_total_return_pct": round((bh_arr[-1] - 1.0) * 100.0, 2),
        "strategy_max_drawdown_pct": round(_max_dd(strat_arr), 2),
        "buy_hold_max_drawdown_pct": round(_max_dd(bh_arr), 2),
        "strategy_sharpe": round(sharpe, 2),
        "trade_legs": int(trades),
        "guard_blocked_days": int(guard_blocks),
        "final_rolling_mae_inr": round(float(np.mean(realized_abs_err[-10:])), 3) if realized_abs_err else 0.0,
        "_strat_curve": strat_arr.tolist(),
        "_bh_curve": bh_arr.tolist(),
    }


def _plot_backtest_report(
    test_dates: pd.Series,
    ens_metrics: Dict[str, Any],
    all_model_metrics: Dict[str, Dict[str, Any]],
    strategy: Dict[str, Any],
    ticker: str,
    save_path: Path = BACKTEST_PNG_PATH,
) -> None:
    plt.style.use("dark_background")
    fig, axes = plt.subplots(3, 1, figsize=(13.5, 11.5), gridspec_kw={"height_ratios": [2.2, 1.5, 1.5]})
    fig.patch.set_facecolor("#0b0f17")
    for ax in axes:
        ax.set_facecolor("#0f1520")
        ax.grid(color="#1f2937", linestyle="--", linewidth=0.6, alpha=0.7)

    dates = pd.to_datetime(test_dates)

    # Panel 1: Out-of-sample Actual vs Predicted INR Close (t+1 & 10-90% Band)
    ax0 = axes[0]
    y_act_1 = ens_metrics["_actual_close_inr"][:, 0]
    y_prd_1 = ens_metrics["_pred_close_inr"][:, 0]
    q10_1 = ens_metrics["_q10_inr"][:, 0]
    q90_1 = ens_metrics["_q90_inr"][:, 0]

    ax0.fill_between(dates, q10_1, q90_1, color="#38bdf8", alpha=0.18, label="10th–90th Band (t+1)")
    ax0.plot(dates, y_act_1, color="#f8fafc", linewidth=1.7, label="Actual Next-Day Close (₹)")
    ax0.plot(dates, y_prd_1, color="#22d3ee", linewidth=1.4, linestyle="--", label="Ensemble Predicted Close (₹)")
    ax0.set_title(
        f"{ticker} Strict Out-of-Sample Evaluation ({dates.iloc[0].strftime('%Y-%m-%d')} to {dates.iloc[-1].strftime('%Y-%m-%d')})",
        fontsize=12,
        fontweight="bold",
        color="#f8fafc",
    )
    ax0.set_ylabel("Price (₹)", color="#cbd5e1")
    ax0.legend(loc="upper left", facecolor="#0b0f17", edgecolor="#334155")

    # Panel 2: Per-Horizon INR MAE Comparison across Models
    ax1 = axes[1]
    horizons = list(ens_metrics["per_horizon"].keys())
    x = np.arange(len(horizons))
    width = 0.16
    colors = {
        "ensemble": "#22d3ee",
        "lightgbm": "#10b981",
        "seq_cnn_gru": "#f59e0b",
        "chronos3": "#a78bfa",
        "pattern_matcher": "#fb7185",
    }
    models_order = ["ensemble", "lightgbm", "seq_cnn_gru", "chronos3", "pattern_matcher"]
    for idx, m_name in enumerate(models_order):
        maes = [all_model_metrics[m_name]["per_horizon"][h]["mae_inr"] for h in horizons]
        ax1.bar(x + (idx - 2) * width, maes, width=width, label=m_name, color=colors[m_name])
    ax1.set_xticks(x)
    ax1.set_xticklabels(horizons, color="#cbd5e1")
    ax1.set_ylabel("Price MAE (₹)", color="#cbd5e1")
    ax1.set_title("Out-of-Sample INR Price MAE by Horizon & Model", fontsize=11, color="#f8fafc")
    ax1.legend(loc="upper left", ncol=5, facecolor="#0b0f17", edgecolor="#334155", fontsize=8.5)

    # Panel 3: Guarded Cost-Aware Strategy vs Buy-and-Hold
    ax2 = axes[2]
    ax2.plot(dates, strategy["_bh_curve"], color="#94a3b8", linewidth=1.5, label=f"Buy & Hold ({strategy['buy_hold_total_return_pct']:+.2f}%)")
    ax2.plot(
        dates,
        strategy["_strat_curve"],
        color="#10b981",
        linewidth=1.8,
        label=f"Guarded Strategy net 0.20% ({strategy['strategy_total_return_pct']:+.2f}%, Sharpe {strategy['strategy_sharpe']})",
    )
    ax2.set_ylabel("Equity (1.0 = Start)", color="#cbd5e1")
    ax2.set_title(
        f"Cost-Aware Strategy Sanity Check (Unknown-Value Guard Blocked {strategy['guard_blocked_days']} Days)",
        fontsize=11,
        color="#f8fafc",
    )
    ax2.legend(loc="upper left", facecolor="#0b0f17", edgecolor="#334155")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def run_backtest(
    primary_ticker: str = PRIMARY_TICKER,
    horizon: int = DEFAULT_HORIZON,
) -> Dict[str, Any]:
    """Evaluate all models + ensemble strictly on the held-out chronological test slice."""
    primary_df = pd.read_parquet(IRFC_DATASET_PATH).sort_values("Date").reset_index(drop=True)
    split = compute_chronological_split(primary_df, horizon=horizon)

    test_indices = primary_df.index[primary_df["Date"] >= split.test_start_date].tolist()
    test_df = primary_df.loc[test_indices].reset_index(drop=True)
    base_closes = test_df["Close"].to_numpy(dtype=np.float64)
    actual_close_deltas = np.stack(
        [test_df[f"target_close_h{h}"].to_numpy(dtype=np.float64) for h in range(1, horizon + 1)],
        axis=1,
    )

    logger.info(
        "Running strict OOS backtest on %s | %d test days (%s -> %s)",
        primary_ticker,
        len(test_df),
        test_df["Date"].iloc[0].strftime("%Y-%m-%d"),
        test_df["Date"].iloc[-1].strftime("%Y-%m-%d"),
    )

    # 1. LightGBM (CPU)
    lgbm_model = joblib.load(LGBM_ARTIFACT_PATH)
    lgbm_deltas = lgbm_model.predict_deltas_batch(test_df)

    # 2. Fuzzy Pattern Matcher (CPU, strictly causal)
    pm_model = joblib.load(PATTERN_MODEL_PATH)
    pm_deltas = np.zeros((len(test_indices), horizon, 7), dtype=np.float64)
    for i, orig_idx in enumerate(test_indices):
        hist = primary_df.iloc[: orig_idx + 1]
        res = pm_model.predict(
            hist,
            horizon=horizon,
            as_of_date=primary_df.loc[orig_idx, "Date"],
            primary_ticker=primary_ticker,
        )
        pm_deltas[i] = res["raw_deltas"]

    # 3. PyTorch 1D-CNN+GRU (GPU FP16 -> cleanup VRAM)
    seq_all, seq_dates = predict_seq_batch(primary_df)
    seq_by_date = {d: seq_all[i] for i, d in enumerate(seq_dates)}
    seq_deltas = np.stack([seq_by_date[pd.Timestamp(d)] for d in test_df["Date"]], axis=0)
    cleanup_gpu()

    # 4. Chronos-3 Foundation Model (single load across all test origins -> cleanup VRAM)
    chronos_deltas, chronos_model_id = predict_chronos_batch_origins(primary_df, test_indices, horizon=horizon)
    cleanup_gpu()

    # 5. Ensemble blend using validation weights
    weights = load_ensemble_weights()
    ens_deltas = np.zeros_like(lgbm_deltas)
    for i in range(len(test_df)):
        ens_deltas[i] = blend_deltas(
            {
                "lightgbm": lgbm_deltas[i],
                "seq_cnn_gru": seq_deltas[i],
                "chronos3": chronos_deltas[i],
                "pattern_matcher": pm_deltas[i],
            },
            weights,
        )

    # Evaluate every model + ensemble
    raw_preds = {
        "ensemble": ens_deltas,
        "lightgbm": lgbm_deltas,
        "seq_cnn_gru": seq_deltas,
        "chronos3": chronos_deltas,
        "pattern_matcher": pm_deltas,
    }
    eval_full = {
        name: _compute_metrics_from_deltas(arr, actual_close_deltas, base_closes)
        for name, arr in raw_preds.items()
    }

    # Cost-aware guarded strategy check
    guard = joblib.load(ANOMALY_GUARD_PATH)
    guard_hist = guard.evaluate_history(test_df)
    strategy_full = _cost_aware_strategy_check(test_df, ens_deltas, guard_hist, guard.mae_threshold_inr)

    # Update rolling MAE in persisted anomaly guard to latest OOS value
    guard.rolling_mae_inr = strategy_full["final_rolling_mae_inr"]
    joblib.dump(guard, ANOMALY_GUARD_PATH)

    # Plot report
    _plot_backtest_report(
        test_df["Date"],
        eval_full["ensemble"],
        eval_full,
        strategy_full,
        primary_ticker,
        BACKTEST_PNG_PATH,
    )

    # Strip internal numpy arrays before JSON serialization
    clean_models = {
        name: {"overall": m["overall"], "per_horizon": m["per_horizon"]}
        for name, m in eval_full.items()
    }
    clean_strategy = {k: v for k, v in strategy_full.items() if not k.startswith("_")}

    metrics_payload = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "ticker": primary_ticker,
        "chronos_model_id": chronos_model_id,
        "ensemble_weights": weights,
        "split": {
            "train_end_date": split.train_end_date.strftime("%Y-%m-%d"),
            "val_start_date": split.val_start_date.strftime("%Y-%m-%d"),
            "val_end_date": split.val_end_date.strftime("%Y-%m-%d"),
            "test_start_date": split.test_start_date.strftime("%Y-%m-%d"),
            "test_end_date": test_df["Date"].iloc[-1].strftime("%Y-%m-%d"),
            "n_train": split.n_train,
            "n_val": split.n_val,
            "n_test": len(test_df),
        },
        "models": clean_models,
        "strategy_sanity_check": clean_strategy,
    }

    # Seed the last 12 OOS trading days into the persistent SQLite forecast ledger and reconcile
    # against realized closes so on-flight correction starts with verified recent residual history.
    try:
        db = TelemetryDB()
        if db.table_counts().get("forecast_reconciliations", 0) == 0:
            all_dates = pd.to_datetime(primary_df["Date"]).dt.strftime("%Y-%m-%d").tolist()
            date_to_pos = {d: idx for idx, d in enumerate(all_dates)}
            seed_start = max(0, len(test_df) - 12)
            for pos in range(seed_start, len(test_df)):
                as_of = pd.Timestamp(test_df["Date"].iloc[pos]).strftime("%Y-%m-%d")
                p_idx = date_to_pos.get(as_of)
                if p_idx is None or p_idx + horizon >= len(all_dates):
                    continue
                bc = float(base_closes[pos])
                t_dates = [all_dates[p_idx + h] for h in range(1, horizon + 1)]
                fc_map: Dict[str, List[Dict[str, Any]]] = {}
                for m_name, arr in raw_preds.items():
                    m_steps = []
                    for h in range(horizon):
                        d = arr[pos, h]
                        c = reconstruct_ohlc_step(bc, d[0], d[1], d[2], d[3], d[4], d[5], d[6])
                        c["horizon_step"] = h + 1
                        c["target_date"] = t_dates[h]
                        m_steps.append(c)
                    fc_map[m_name] = m_steps
                db.insert_price_forecasts(
                    run_id=f"oos_seed_{as_of}",
                    ticker=primary_ticker,
                    as_of_date=as_of,
                    base_close=bc,
                    forecasts_by_model=fc_map,
                    metadata={"seed": "oos_backtest"},
                )
            reconcile_stored_forecasts(ticker=primary_ticker, db=db)
    except Exception as exc:
        logger.debug("OOS ledger seed skipped: %s", exc)

    METRICS_JSON_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    logger.info(
        "Backtest complete | Ensemble OOS Overall MAE=₹%.2f | MAPE=%.2f%% | DirAcc=%.1f%% | BandCov=%.1f%%",
        clean_models["ensemble"]["overall"]["mae_inr"],
        clean_models["ensemble"]["overall"]["mape_pct"],
        clean_models["ensemble"]["overall"]["directional_accuracy_pct"],
        clean_models["ensemble"]["overall"]["band_10_90_coverage_pct"],
    )
    return metrics_payload


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_backtest()
