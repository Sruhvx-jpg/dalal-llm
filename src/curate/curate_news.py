"""News curation with IST post-3:30 PM next-trading-day alignment and FinBERT GPU FP16 scoring."""

from __future__ import annotations

import logging
import re
from datetime import date, datetime, time as dtime, timedelta
from typing import Any, Dict, List, Optional, Sequence
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.collect.market_data import load_daily_market_data
from src.collect.news_scraper import NEWS_RAW_CSV
from src.config import (
    CURATED_DIR,
    FINBERT_BATCH_SIZE,
    NSE_FIXED_HOLIDAYS,
    PRIMARY_TICKER,
    cleanup_gpu,
    get_torch_device,
)
from src.storage.telemetry_db import TelemetryDB

logger = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")
MARKET_CLOSE_IST = dtime(15, 30, 0)

NEWS_DAILY_PARQUET = CURATED_DIR / "news_daily.parquet"
NEWS_SCORED_PARQUET = CURATED_DIR / "news_scored.parquet"

KEYWORD_PATTERNS: Dict[str, re.Pattern[str]] = {
    "is_earnings": re.compile(
        r"\b(q[1-4]|fy\d{2,4}|quarter|earnings|results|net profit|pat|revenue|dividend|board meeting|financial results)\b",
        re.IGNORECASE,
    ),
    "is_capex_budget": re.compile(
        r"\b(budget|capex|capital expenditure|union budget|railway outlay|railways allocation|infra push|vande bharat|rolling stock)\b",
        re.IGNORECASE,
    ),
    "is_ofs_stake": re.compile(
        r"\b(ofs|offer for sale|stake sale|disinvestment|divestment|dipam|government stake|promoter holding|mps|minimum public shareholding)\b",
        re.IGNORECASE,
    ),
    "is_rbi_rates": re.compile(
        r"\b(rbi|repo rate|mpc|interest rate|bond yield|ncd|borrowing|refinanc|rate cut|rate hike|liquidity)\b",
        re.IGNORECASE,
    ),
    "is_order_win": re.compile(
        r"\b(order win|bagged|bags|awarded|contract|loa|letter of award|mou|agreement|project worth|lowest bidder|l1)\b",
        re.IGNORECASE,
    ),
}


def align_ist_to_trading_date(
    published_ist: str | datetime | pd.Timestamp,
    trading_dates: Optional[Sequence[date]] = None,
) -> date:
    """Map an IST publication timestamp to its causal NSE trading date.

    Strict Zero-Leakage Rule:
      - Any news published strictly AFTER 15:30:00 IST on day D is mapped to the
        NEXT trading day (> D).
      - News published at or before 15:30:00 IST on a trading day maps to D.
      - News published on weekends/holidays maps to the next trading day (> D).
    """
    ts = pd.Timestamp(published_ist)
    if ts.tzinfo is None:
        ts = ts.tz_localize("Asia/Kolkata")
    else:
        ts = ts.tz_convert("Asia/Kolkata")

    d = ts.date()
    t = ts.time()
    after_close = t > MARKET_CLOSE_IST

    if trading_dates:
        # Use observed NSE trading calendar up to its last date, then business-day calendar
        sorted_dates = sorted(trading_dates)
        max_known = sorted_dates[-1]
        if d <= max_known:
            if after_close:
                for td in sorted_dates:
                    if td > d:
                        return td
                # Published after close on the very latest trading date -> next business day
                cur = d + timedelta(days=1)
                while cur.weekday() >= 5 or (cur.month, cur.day) in NSE_FIXED_HOLIDAYS:
                    cur += timedelta(days=1)
                return cur
            else:
                # On or before 15:30 IST: map to first trading day >= d
                for td in sorted_dates:
                    if td >= d:
                        return td

    # Fallback business-day calendar (for dates beyond latest known parquet candle)
    cur = d + timedelta(days=1) if after_close else d
    while cur.weekday() >= 5 or (cur.month, cur.day) in NSE_FIXED_HOLIDAYS:
        cur += timedelta(days=1)
    return cur


def _score_with_finbert(texts: List[str], batch_size: int = FINBERT_BATCH_SIZE) -> List[Dict[str, Any]]:
    """Run ProsusAI/finbert sequentially with FP16 on CUDA (auto-fallback to CPU on OOM)."""
    if not texts:
        return []

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_name = "ProsusAI/finbert"
    device = get_torch_device()
    results: List[Dict[str, Any]] = []

    tokenizer = None
    model = None
    try:
        logger.info("Loading %s on %s (batch_size=%d)...", model_name, device, batch_size)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        model.eval()
        model.to(device)

        id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
        pos_idx = next((i for i, lbl in id2label.items() if "pos" in lbl), 0)
        neg_idx = next((i for i, lbl in id2label.items() if "neg" in lbl), 1)

        idx = 0
        while idx < len(texts):
            batch = texts[idx : idx + batch_size]
            try:
                enc = tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors="pt",
                )
                enc = {k: v.to(device) for k, v in enc.items()}

                with torch.no_grad():
                    if device == "cuda":
                        with torch.amp.autocast("cuda"):
                            logits = model(**enc).logits
                    else:
                        logits = model(**enc).logits
                    probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()

                for row in probs:
                    p_pos = float(row[pos_idx])
                    p_neg = float(row[neg_idx])
                    score = float(np.clip(p_pos - p_neg, -1.0, 1.0))
                    top_label = id2label[int(np.argmax(row))]
                    results.append(
                        {
                            "sentiment_score": round(score, 4),
                            "sentiment_label": top_label,
                            "max_abs_sentiment": round(abs(score), 4),
                        }
                    )
                idx += batch_size
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and device == "cuda":
                    logger.warning("FinBERT CUDA OOM -> falling back to CPU cleanly.")
                    model.to("cpu")
                    device = "cpu"
                    cleanup_gpu()
                else:
                    raise
    except Exception as exc:
        logger.warning("FinBERT model unavailable (%s); using deterministic lexical fallback.", exc)
        pos_words = {"surge", "jump", "gain", "rally", "profit", "win", "bag", "dividend", "boost", "record", "growth", "upgrade", "buy"}
        neg_words = {"fall", "drop", "slump", "loss", "ofs", "stake sale", "cut", "downgrade", "crash", "decline", "weak", "sell", "penalty"}
        results = []
        for t in texts:
            tl = t.lower()
            p = sum(1 for w in pos_words if w in tl)
            n = sum(1 for w in neg_words if w in tl)
            score = float(np.clip((p - n) / max(1, p + n) * 0.65, -1.0, 1.0)) if (p + n) > 0 else 0.0
            lbl = "positive" if score > 0.1 else "negative" if score < -0.1 else "neutral"
            results.append(
                {
                    "sentiment_score": round(score, 4),
                    "sentiment_label": lbl,
                    "max_abs_sentiment": round(abs(score), 4),
                }
            )
    finally:
        # Strict 4 GB VRAM rule: immediately unload FinBERT and clear cache
        if model is not None:
            del model
        if tokenizer is not None:
            del tokenizer
        cleanup_gpu()

    return results


def curate_news(primary_ticker: str = PRIMARY_TICKER, persist_db: bool = True) -> pd.DataFrame:
    """Align raw news to NSE trading dates, score with FinBERT, and aggregate daily covariates."""
    daily_cols = [
        "trading_date",
        "sentiment_score",
        "news_count",
        "max_abs_sentiment",
        "event_flag",
        "is_earnings",
        "is_capex_budget",
        "is_ofs_stake",
        "is_rbi_rates",
        "is_order_win",
    ]

    if not NEWS_RAW_CSV.exists():
        logger.warning("No raw news file at %s; writing empty curated news parquet.", NEWS_RAW_CSV)
        empty = pd.DataFrame(columns=daily_cols)
        empty.to_parquet(NEWS_DAILY_PARQUET, index=False)
        return empty

    raw = pd.read_csv(NEWS_RAW_CSV)
    if raw.empty:
        empty = pd.DataFrame(columns=daily_cols)
        empty.to_parquet(NEWS_DAILY_PARQUET, index=False)
        return empty

    market_df = load_daily_market_data(primary_ticker)
    trading_dates: Optional[List[date]] = (
        [d.date() for d in market_df.index] if not market_df.empty else None
    )

    df = raw.copy()
    df["title"] = df["title"].astype(str).str.strip()
    df["trading_date"] = df["published_ist"].apply(
        lambda x: align_ist_to_trading_date(x, trading_dates).isoformat()
    )

    # Keyword flags
    for flag_col, pattern in KEYWORD_PATTERNS.items():
        df[flag_col] = df["title"].apply(lambda s: 1 if pattern.search(s) else 0)

    # FinBERT scoring
    scored = _score_with_finbert(df["title"].tolist(), batch_size=FINBERT_BATCH_SIZE)
    df["sentiment_score"] = [s["sentiment_score"] for s in scored]
    df["sentiment_label"] = [s["sentiment_label"] for s in scored]
    df["max_abs_sentiment"] = [s["max_abs_sentiment"] for s in scored]

    df.to_parquet(NEWS_SCORED_PARQUET, index=False)

    if persist_db:
        db = TelemetryDB()
        n_up = db.upsert_news_events(df.to_dict(orient="records"))
        logger.info("Upserted %d FinBERT-scored news events into SQLite.", n_up)

    # Aggregate daily covariates
    agg = (
        df.groupby("trading_date", as_index=False)
        .agg(
            sentiment_score=("sentiment_score", "mean"),
            news_count=("title", "count"),
            max_abs_sentiment=("max_abs_sentiment", "max"),
            is_earnings=("is_earnings", "max"),
            is_capex_budget=("is_capex_budget", "max"),
            is_ofs_stake=("is_ofs_stake", "max"),
            is_rbi_rates=("is_rbi_rates", "max"),
            is_order_win=("is_order_win", "max"),
        )
        .sort_values("trading_date")
        .reset_index(drop=True)
    )
    agg["event_flag"] = (
        (agg["news_count"] >= 1)
        | (agg["max_abs_sentiment"] >= 0.35)
        | (agg["is_earnings"] > 0)
        | (agg["is_capex_budget"] > 0)
        | (agg["is_ofs_stake"] > 0)
        | (agg["is_rbi_rates"] > 0)
        | (agg["is_order_win"] > 0)
    ).astype(int)

    agg = agg[daily_cols]
    agg.to_parquet(NEWS_DAILY_PARQUET, index=False)
    logger.info("Saved daily curated FinBERT features (%d dates) to %s", len(agg), NEWS_DAILY_PARQUET)
    return agg


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    curate_news()
