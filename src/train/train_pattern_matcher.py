"""Fuzzy 3-Candle & 5-Candle Pattern Projector using Cosine Similarity + DTW."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_HORIZON,
    MODELS_DIR,
    PRIMARY_TICKER,
    next_nse_trading_days,
    reconstruct_ohlc_step,
)
from src.curate.build_dataset import BASKET_DATASET_PATH

logger = logging.getLogger(__name__)

PATTERN_MODEL_PATH = MODELS_DIR / "pattern_matcher.pkl"


def _dtw_distance(seq_a: np.ndarray, seq_b: np.ndarray) -> float:
    """Exact multivariate Dynamic Time Warping distance on short candle windows (3 or 5 steps)."""
    n, m = seq_a.shape[0], seq_b.shape[0]
    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = float(np.linalg.norm(seq_a[i - 1] - seq_b[j - 1]))
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[n, m] / max(n, m))


def _encode_candle_window(df_slice: pd.DataFrame) -> np.ndarray:
    """Encode a K-candle OHLCV window relative to the final candle's close into shape (K, 6)."""
    base_c = float(df_slice["Close"].iloc[-1])
    if base_c <= 0:
        base_c = 1.0
    o = (df_slice["Open"].to_numpy(dtype=np.float64) - base_c) / base_c
    h = (df_slice["High"].to_numpy(dtype=np.float64) - base_c) / base_c
    l = (df_slice["Low"].to_numpy(dtype=np.float64) - base_c) / base_c
    c = (df_slice["Close"].to_numpy(dtype=np.float64) - base_c) / base_c
    body = df_slice["body_pct"].to_numpy(dtype=np.float64)
    vol_r = np.log1p(np.clip(df_slice["vol_ratio_20"].to_numpy(dtype=np.float64), 0.0, 10.0)) * 0.03
    mat = np.stack([o, h, l, c, body, vol_r], axis=-1)
    # Normalize scale by window dispersion so shape similarity dominates pure volatility magnitude
    scale = float(np.std(mat[:, :4])) + 1e-4
    mat[:, :5] = np.clip(mat[:, :5] / (scale * 3.0), -4.0, 4.0)
    return mat.astype(np.float32)


class FuzzyPatternMatcher:
    """Indexes rolling 3-candle and 5-candle normalized sequences across the full basket."""

    def __init__(self, horizon: int = DEFAULT_HORIZON, top_k: int = 30) -> None:
        self.horizon = horizon
        self.top_k = top_k
        self.indexes: Dict[int, Dict[str, Any]] = {}

    def fit(self, basket_df: pd.DataFrame) -> "FuzzyPatternMatcher":
        """Build 3-candle and 5-candle sequence banks with timestamps for zero-leakage querying."""
        for window in (3, 5):
            seqs: List[np.ndarray] = []
            flats: List[np.ndarray] = []
            targets: List[np.ndarray] = []
            dates: List[np.int64] = []
            tickers: List[str] = []
            closes: List[float] = []

            for ticker, grp in basket_df.groupby("ticker"):
                g = grp.sort_values("Date").reset_index(drop=True)
                if len(g) <= window + self.horizon:
                    continue
                for i in range(window - 1, len(g)):
                    win_df = g.iloc[i - window + 1 : i + 1]
                    seq = _encode_candle_window(win_df)
                    flat = seq.reshape(-1)
                    norm = float(np.linalg.norm(flat)) + 1e-8
                    flat_unit = (flat / norm).astype(np.float32)

                    # Target tensor shape (horizon, 4): [open, high, low, close] relative deltas
                    row = g.iloc[i]
                    t_mat = np.zeros((self.horizon, 4), dtype=np.float32)
                    for h in range(1, self.horizon + 1):
                        t_mat[h - 1, 0] = float(row[f"target_open_h{h}"])
                        t_mat[h - 1, 1] = float(row[f"target_high_h{h}"])
                        t_mat[h - 1, 2] = float(row[f"target_low_h{h}"])
                        t_mat[h - 1, 3] = float(row[f"target_close_h{h}"])

                    seqs.append(seq)
                    flats.append(flat_unit)
                    targets.append(t_mat)
                    dates.append(pd.Timestamp(row["Date"]).value)
                    tickers.append(str(ticker))
                    closes.append(float(row["Close"]))

            self.indexes[window] = {
                "seqs": np.asarray(seqs, dtype=np.float32),
                "flats": np.asarray(flats, dtype=np.float32),
                "targets": np.asarray(targets, dtype=np.float32),
                "dates": np.asarray(dates, dtype=np.int64),
                "tickers": np.asarray(tickers),
                "closes": np.asarray(closes, dtype=np.float32),
            }
            logger.info("Indexed %d %d-candle patterns across basket.", len(seqs), window)
        return self

    def _query_window(
        self,
        history_df: pd.DataFrame,
        window: int,
        as_of_date: Optional[pd.Timestamp] = None,
        primary_ticker: str = PRIMARY_TICKER,
        preselect: int = 120,
    ) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        """Retrieve top-K historical matches strictly BEFORE as_of_date - embargo."""
        bank = self.indexes[window]
        q_df = history_df.tail(window)
        q_seq = _encode_candle_window(q_df)
        q_flat = q_seq.reshape(-1)
        q_unit = (q_flat / (float(np.linalg.norm(q_flat)) + 1e-8)).astype(np.float32)

        # Causal date mask: exclude any historical pattern whose target window overlaps query date
        if as_of_date is not None:
            cutoff_ns = (pd.Timestamp(as_of_date) - pd.Timedelta(days=self.horizon + 4)).value
            valid_idx = np.where(bank["dates"] <= cutoff_ns)[0]
        else:
            valid_idx = np.arange(len(bank["dates"]))

        if len(valid_idx) < self.top_k:
            valid_idx = np.arange(len(bank["dates"]))

        cos_sims = bank["flats"][valid_idx] @ q_unit
        n_pre = min(preselect, len(valid_idx))
        top_local = np.argpartition(cos_sims, -n_pre)[-n_pre:]
        cand_idx = valid_idx[top_local]

        scored: List[Tuple[float, float, float, int]] = []
        for idx in cand_idx:
            c_sim = float(bank["flats"][idx] @ q_unit)
            dtw = _dtw_distance(q_seq, bank["seqs"][idx])
            dtw_sim = float(np.exp(-1.5 * dtw))
            # Mild affinity boost (+5%) if match comes from the primary ticker itself
            ticker_bonus = 0.05 if bank["tickers"][idx] == primary_ticker else 0.0
            score = 0.55 * ((c_sim + 1.0) * 0.5) + 0.45 * dtw_sim + ticker_bonus
            scored.append((score, c_sim, dtw, int(idx)))

        scored.sort(key=lambda x: x[0], reverse=True)
        chosen = scored[: self.top_k]

        weights = np.array([max(1e-4, x[0]) for x in chosen], dtype=np.float64)
        weights /= weights.sum()
        matched_targets = np.stack([bank["targets"][x[3]] for x in chosen], axis=0)

        match_records: List[Dict[str, Any]] = []
        for score, c_sim, dtw, idx in chosen[:10]:
            t_arr = bank["targets"][idx]
            match_records.append(
                {
                    "ticker": str(bank["tickers"][idx]),
                    "date": pd.Timestamp(int(bank["dates"][idx])).strftime("%Y-%m-%d"),
                    "window": window,
                    "similarity": round(float(score), 4),
                    "cosine_sim": round(float(c_sim), 4),
                    "dtw_dist": round(float(dtw), 4),
                    "next_1d_ret_pct": round(float(t_arr[0, 3]) * 100.0, 2),
                    "next_5d_ret_pct": round(float(t_arr[-1, 3]) * 100.0, 2),
                }
            )
        return matched_targets, weights, match_records

    def predict(
        self,
        history_df: pd.DataFrame,
        horizon: int = DEFAULT_HORIZON,
        as_of_date: Optional[pd.Timestamp] = None,
        primary_ticker: str = PRIMARY_TICKER,
    ) -> Dict[str, Any]:
        """Blend 3-candle and 5-candle empirical paths into INR OHLC + 10/50/90 bands."""
        if len(history_df) < 5:
            raise ValueError("Need at least 5 historical candles for pattern matching.")

        if as_of_date is None and "Date" in history_df.columns:
            as_of_date = pd.Timestamp(history_df["Date"].iloc[-1])

        base_close = float(history_df["Close"].iloc[-1])
        t3, w3, rec3 = self._query_window(history_df, 3, as_of_date, primary_ticker)
        t5, w5, rec5 = self._query_window(history_df, 5, as_of_date, primary_ticker)

        # Combine 3-candle (45%) and 5-candle (55%) empirical distributions
        all_targets = np.concatenate([t3, t5], axis=0)
        all_weights = np.concatenate([w3 * 0.45, w5 * 0.55], axis=0)
        all_weights /= all_weights.sum()

        eff_h = min(horizon, self.horizon)
        target_dates = next_nse_trading_days(as_of_date, horizon)

        steps: List[Dict[str, Any]] = []
        raw_deltas = np.zeros((horizon, 7), dtype=np.float64)

        for h in range(horizon):
            src_h = min(h, eff_h - 1)
            scale_ext = (h + 1) / eff_h if h >= eff_h else 1.0
            vals = all_targets[:, src_h, :] * scale_ext  # (60, 4)

            # Weighted median approximation / quantile estimation
            d_open = float(np.average(vals[:, 0], weights=all_weights))
            d_high = float(np.average(vals[:, 1], weights=all_weights))
            d_low = float(np.average(vals[:, 2], weights=all_weights))
            d_close = float(np.median(vals[:, 3]))
            d_q10 = float(np.percentile(vals[:, 3], 10))
            d_q50 = float(np.percentile(vals[:, 3], 50))
            d_q90 = float(np.percentile(vals[:, 3], 90))

            raw_deltas[h] = [d_open, d_high, d_low, d_close, d_q10, d_q50, d_q90]
            candle = reconstruct_ohlc_step(
                base_close, d_open, d_high, d_low, d_close, d_q10, d_q50, d_q90
            )
            candle["horizon_step"] = h + 1
            candle["target_date"] = target_dates[h]
            steps.append(candle)

        win_rate_1d = float(np.mean(all_targets[:, 0, 3] > 0.0) * 100.0)
        win_rate_horizon = float(np.mean(all_targets[:, eff_h - 1, 3] > 0.0) * 100.0)

        return {
            "steps": steps,
            "raw_deltas": raw_deltas,
            "win_rate_1d_pct": round(win_rate_1d, 2),
            "win_rate_horizon_pct": round(win_rate_horizon, 2),
            "top_3candle_matches": rec3[:6],
            "top_5candle_matches": rec5[:6],
        }


def train_and_save_pattern_matcher(
    horizon: int = DEFAULT_HORIZON,
    save_path: Path = PATTERN_MODEL_PATH,
) -> FuzzyPatternMatcher:
    basket_df = pd.read_parquet(BASKET_DATASET_PATH)
    matcher = FuzzyPatternMatcher(horizon=horizon, top_k=30).fit(basket_df)
    joblib.dump(matcher, save_path)
    logger.info("Saved FuzzyPatternMatcher to %s", save_path)
    return matcher


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train_and_save_pattern_matcher()
