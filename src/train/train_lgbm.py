"""LightGBM Direct Multi-Step Candlestick & Quantile Predictor."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_HORIZON,
    FEATURE_COLUMNS,
    LGBM_DIR,
    N_JOBS,
    PRIMARY_TICKER,
    RANDOM_SEED,
    next_nse_trading_days,
    reconstruct_ohlc_step,
)
from src.curate.build_dataset import BASKET_DATASET_PATH, IRFC_DATASET_PATH
from src.train.splits import compute_chronological_split

logger = logging.getLogger(__name__)

LGBM_ARTIFACT_PATH = LGBM_DIR / "lgbm_models.pkl"


def _make_sample_weights(df: pd.DataFrame, primary_ticker: str) -> np.ndarray:
    """Weight primary ticker higher (4x) and gently emphasize more recent market regimes."""
    dates = pd.to_datetime(df["Date"])
    max_d = dates.max()
    age_years = ((max_d - dates).dt.days / 365.25).clip(lower=0.0)
    recency = np.exp(-0.12 * age_years.to_numpy(dtype=np.float64))
    ticker_w = np.where(df["ticker"].to_numpy() == primary_ticker, 4.0, 1.0)
    return (ticker_w * recency).astype(np.float64)


class LightGBMCandlestickModel:
    """Direct multi-step LightGBM OHLC + 10/50/90 quantile regressor."""

    def __init__(self, horizon: int = DEFAULT_HORIZON, feature_cols: List[str] = FEATURE_COLUMNS) -> None:
        self.horizon = horizon
        self.feature_cols = list(feature_cols)
        self.models: Dict[str, Any] = {}
        self.best_params: Dict[str, Any] = {}
        self.val_mae_by_h: Dict[int, float] = {}

    def fit(
        self,
        basket_df: pd.DataFrame,
        primary_df: pd.DataFrame,
        primary_ticker: str = PRIMARY_TICKER,
    ) -> "LightGBMCandlestickModel":
        split = compute_chronological_split(primary_df, horizon=self.horizon)

        train_df = basket_df[basket_df["Date"] <= split.train_end_date].copy()
        val_df = primary_df[
            (primary_df["Date"] >= split.val_start_date) & (primary_df["Date"] <= split.val_end_date)
        ].copy()

        X_tr = train_df[self.feature_cols].to_numpy(dtype=np.float32)
        X_va = val_df[self.feature_cols].to_numpy(dtype=np.float32)
        w_tr = _make_sample_weights(train_df, primary_ticker)

        # Chronological validation hyperparameter sweep on h=1 & h=3 close targets
        candidates = [
            {"num_leaves": 15, "learning_rate": 0.03, "min_child_samples": 40, "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 1.0, "reg_lambda": 5.0},
            {"num_leaves": 31, "learning_rate": 0.03, "min_child_samples": 25, "subsample": 0.8, "colsample_bytree": 0.75, "reg_alpha": 0.5, "reg_lambda": 2.0},
            {"num_leaves": 12, "learning_rate": 0.02, "min_child_samples": 60, "subsample": 0.75, "colsample_bytree": 0.7, "reg_alpha": 2.0, "reg_lambda": 8.0},
        ]

        best_score = float("inf")
        best_cfg = candidates[0]
        probe_hs = [1, min(3, self.horizon)]
        for cfg in candidates:
            errs = []
            for h in probe_hs:
                y_tr = train_df[f"target_close_h{h}"].to_numpy(dtype=np.float32)
                y_va = val_df[f"target_close_h{h}"].to_numpy(dtype=np.float32)
                m = lgb.LGBMRegressor(
                    objective="huber",
                    n_estimators=450,
                    n_jobs=N_JOBS,
                    random_state=RANDOM_SEED,
                    verbose=-1,
                    **cfg,
                )
                m.fit(
                    X_tr,
                    y_tr,
                    sample_weight=w_tr,
                    eval_set=[(X_va, y_va)],
                    callbacks=[lgb.early_stopping(35, verbose=False)],
                )
                pred = m.predict(X_va)
                errs.append(float(np.mean(np.abs(pred - y_va))))
            score = float(np.mean(errs))
            if score < best_score:
                best_score = score
                best_cfg = cfg

        self.best_params = dict(best_cfg)
        logger.info("LightGBM selected params %s (val probe delta MAE=%.5f)", best_cfg, best_score)

        # Train direct multi-step models for every horizon h=1..N
        for h in range(1, self.horizon + 1):
            for field in ("open", "high", "low", "close"):
                col = f"target_{field}_h{h}"
                y_tr = train_df[col].to_numpy(dtype=np.float32)
                y_va = val_df[col].to_numpy(dtype=np.float32)
                model = lgb.LGBMRegressor(
                    objective="huber",
                    n_estimators=600,
                    n_jobs=N_JOBS,
                    random_state=RANDOM_SEED + h,
                    verbose=-1,
                    **best_cfg,
                )
                model.fit(
                    X_tr,
                    y_tr,
                    sample_weight=w_tr,
                    eval_set=[(X_va, y_va)],
                    callbacks=[lgb.early_stopping(40, verbose=False)],
                )
                self.models[f"{field}_h{h}"] = model
                if field == "close":
                    val_pred = model.predict(X_va)
                    self.val_mae_by_h[h] = float(np.mean(np.abs(val_pred - y_va)))

            # Quantile close models (10th, 50th, 90th)
            y_tr_c = train_df[f"target_close_h{h}"].to_numpy(dtype=np.float32)
            y_va_c = val_df[f"target_close_h{h}"].to_numpy(dtype=np.float32)
            for q_name, alpha in (("q10", 0.10), ("q50", 0.50), ("q90", 0.90)):
                qm = lgb.LGBMRegressor(
                    objective="quantile",
                    alpha=alpha,
                    n_estimators=500,
                    n_jobs=N_JOBS,
                    random_state=RANDOM_SEED + 100 + h,
                    verbose=-1,
                    **best_cfg,
                )
                qm.fit(
                    X_tr,
                    y_tr_c,
                    sample_weight=w_tr,
                    eval_set=[(X_va, y_va_c)],
                    callbacks=[lgb.early_stopping(35, verbose=False)],
                )
                self.models[f"{q_name}_h{h}"] = qm

        logger.info("Trained %d LightGBM direct multi-step models.", len(self.models))
        return self

    def predict_deltas_batch(self, X_df: pd.DataFrame) -> np.ndarray:
        """Return array of shape (N_rows, horizon, 7): [open, high, low, close, q10, q50, q90]."""
        X = X_df[self.feature_cols].to_numpy(dtype=np.float32)
        out = np.zeros((len(X), self.horizon, 7), dtype=np.float64)
        for h in range(1, self.horizon + 1):
            out[:, h - 1, 0] = self.models[f"open_h{h}"].predict(X)
            out[:, h - 1, 1] = self.models[f"high_h{h}"].predict(X)
            out[:, h - 1, 2] = self.models[f"low_h{h}"].predict(X)
            out[:, h - 1, 3] = self.models[f"close_h{h}"].predict(X)
            out[:, h - 1, 4] = self.models[f"q10_h{h}"].predict(X)
            out[:, h - 1, 5] = self.models[f"q50_h{h}"].predict(X)
            out[:, h - 1, 6] = self.models[f"q90_h{h}"].predict(X)
        return out

    def predict_single(
        self,
        row_df: pd.DataFrame,
        horizon: int = DEFAULT_HORIZON,
    ) -> Dict[str, Any]:
        """Predict next-N INR candlesticks from the latest feature row."""
        last = row_df.tail(1)
        base_close = float(last["Close"].iloc[0])
        as_of_date = pd.Timestamp(last["Date"].iloc[0])
        deltas_full = self.predict_deltas_batch(last)[0]  # (self.horizon, 7)

        target_dates = next_nse_trading_days(as_of_date, horizon)
        steps: List[Dict[str, Any]] = []
        out_deltas = np.zeros((horizon, 7), dtype=np.float64)

        for h in range(horizon):
            if h < self.horizon:
                d = deltas_full[h]
            else:
                # Linearly extrapolate beyond trained horizon if user asks for --horizon > 5
                step_drift = deltas_full[-1] - deltas_full[-2] if self.horizon >= 2 else deltas_full[-1] * 0.2
                d = deltas_full[-1] + step_drift * (h - self.horizon + 1)
            out_deltas[h] = d
            candle = reconstruct_ohlc_step(base_close, d[0], d[1], d[2], d[3], d[4], d[5], d[6])
            candle["horizon_step"] = h + 1
            candle["target_date"] = target_dates[h]
            steps.append(candle)

        return {"steps": steps, "raw_deltas": out_deltas}


def train_and_save_lgbm(
    primary_ticker: str = PRIMARY_TICKER,
    horizon: int = DEFAULT_HORIZON,
    save_path: Path = LGBM_ARTIFACT_PATH,
) -> LightGBMCandlestickModel:
    basket_df = pd.read_parquet(BASKET_DATASET_PATH)
    primary_df = pd.read_parquet(IRFC_DATASET_PATH)
    model = LightGBMCandlestickModel(horizon=horizon).fit(basket_df, primary_df, primary_ticker)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, save_path)
    logger.info("Saved LightGBMCandlestickModel to %s", save_path)
    return model


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train_and_save_lgbm()
