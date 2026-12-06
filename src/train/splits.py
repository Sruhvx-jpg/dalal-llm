"""Strict chronological split helpers with horizon embargo to guarantee zero leakage."""

from __future__ import annotations

from dataclasses import dataclass
import pandas as pd

from src.config import DEFAULT_HORIZON, TRAIN_RATIO, VAL_RATIO


@dataclass(frozen=True)
class ChronologicalSplit:
    train_end_date: pd.Timestamp
    val_start_date: pd.Timestamp
    val_end_date: pd.Timestamp
    test_start_date: pd.Timestamp
    n_total: int
    n_train: int
    n_val: int
    n_test: int


def compute_chronological_split(
    primary_df: pd.DataFrame,
    horizon: int = DEFAULT_HORIZON,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
) -> ChronologicalSplit:
    """Compute embargoed chronological split dates strictly on primary ticker trading dates.

    Embargo guarantees that the last target of the train split (Date + horizon) occurs
    strictly before val_start_date, and the last target of the val split occurs strictly
    before test_start_date.
    """
    dates = pd.to_datetime(primary_df["Date"]).sort_values().unique()
    n = len(dates)
    if n < 60:
        raise ValueError(f"Insufficient primary ticker rows ({n}) for chronological split.")

    val_start_idx = max(horizon + 20, int(n * train_ratio))
    test_start_idx = max(val_start_idx + horizon + 15, int(n * (train_ratio + val_ratio)))
    test_start_idx = min(test_start_idx, n - max(20, horizon + 5))

    train_end_idx = max(10, val_start_idx - horizon - 1)
    val_end_idx = max(val_start_idx + 5, test_start_idx - horizon - 1)

    train_end_date = pd.Timestamp(dates[train_end_idx])
    val_start_date = pd.Timestamp(dates[val_start_idx])
    val_end_date = pd.Timestamp(dates[val_end_idx])
    test_start_date = pd.Timestamp(dates[test_start_idx])

    n_train = int((primary_df["Date"] <= train_end_date).sum())
    n_val = int(((primary_df["Date"] >= val_start_date) & (primary_df["Date"] <= val_end_date)).sum())
    n_test = int((primary_df["Date"] >= test_start_date).sum())

    return ChronologicalSplit(
        train_end_date=train_end_date,
        val_start_date=val_start_date,
        val_end_date=val_end_date,
        test_start_date=test_start_date,
        n_total=n,
        n_train=n_train,
        n_val=n_val,
        n_test=n_test,
    )
