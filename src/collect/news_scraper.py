"""Real dated news & corporate filings collector (Google News RSS, BSE API, yfinance)."""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Dict, List, Optional
from urllib.parse import quote_plus
from zoneinfo import ZoneInfo

import feedparser
import pandas as pd
import requests
import yfinance as yf

from src.config import BASKET_TICKERS, IRFC_BSE_SCRIP, PRIMARY_TICKER, RAW_DIR

logger = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")
NEWS_RAW_CSV = RAW_DIR / "news_raw.csv"

GOOGLE_NEWS_QUERIES: List[str] = [
    "IRFC share",
    "Indian Railway Finance Corporation",
    "Indian Railways capex",
    "Railway PSU stocks",
    "IRFC results OR dividend OR OFS",
    "RVNL OR IRCON order",
]

BSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.bseindia.com/",
    "Origin": "https://www.bseindia.com",
}


def _to_ist_iso(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(IST).isoformat()


def _parse_any_timestamp(val: Any) -> Optional[str]:
    """Parse RSS RFC-2822, ISO-8601, epoch seconds, or BSE date strings to IST ISO string."""
    if val is None or val == "":
        return None
    if isinstance(val, (int, float)):
        try:
            return _to_ist_iso(datetime.fromtimestamp(float(val), tz=timezone.utc))
        except Exception:
            return None

    s = str(val).strip()
    if not s:
        return None

    # RFC 2822 (Google News RSS)
    try:
        dt = parsedate_to_datetime(s)
        return _to_ist_iso(dt)
    except Exception:
        pass

    # ISO-8601 / pandas parser
    try:
        ts = pd.to_datetime(s, utc=True)
        if not pd.isna(ts):
            return ts.tz_convert("Asia/Kolkata").isoformat()
    except Exception:
        pass

    # BSE local IST formats (no tz suffix)
    for fmt in (
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S",
        "%d/%m/%Y %H:%M:%S",
        "%d %b %Y %H:%M:%S",
        "%d-%m-%Y %H:%M:%S",
    ):
        try:
            dt = datetime.strptime(s[:26], fmt).replace(tzinfo=IST)
            return dt.isoformat()
        except Exception:
            continue
    return None


def _norm_title(title: str) -> str:
    t = re.sub(r"\s+-\s+[A-Za-z0-9 .&]+$", "", title.strip())
    t = re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()
    return t


def fetch_google_news_rss(queries: List[str]) -> List[Dict[str, Any]]:
    """Scrape Google News RSS feeds for Indian railway / IRFC queries."""
    items: List[Dict[str, Any]] = []
    for query in queries:
        url = (
            f"https://news.google.com/rss/search?q={quote_plus(query)}"
            "&hl=en-IN&gl=IN&ceid=IN:en"
        )
        try:
            resp = requests.get(
                url,
                headers={"User-Agent": BSE_HEADERS["User-Agent"]},
                timeout=15,
            )
            feed = feedparser.parse(resp.content if resp.status_code == 200 else url)
            for entry in feed.entries:
                title = str(entry.get("title", "")).strip()
                if not title:
                    continue
                pub_raw = entry.get("published") or entry.get("updated")
                pub_ist = _parse_any_timestamp(pub_raw)
                if not pub_ist:
                    continue
                items.append(
                    {
                        "published_ist": pub_ist,
                        "source": f"google_news:{query[:28]}",
                        "ticker": PRIMARY_TICKER,
                        "title": title,
                        "url": str(entry.get("link", "")),
                    }
                )
        except Exception as exc:
            logger.warning("Google News RSS failed for '%s': %s", query, exc)
        time.sleep(0.35)
    return items


def fetch_bse_announcements(scrip_code: str = IRFC_BSE_SCRIP, lookback_days: int = 365) -> List[Dict[str, Any]]:
    """Fetch corporate filings from BSE India Announcements API with retry & curl_cffi fallback."""
    items: List[Dict[str, Any]] = []
    end_dt = datetime.now(IST).date()
    start_dt = end_dt - timedelta(days=lookback_days)

    url = (
        "https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w"
        f"?pageno=1&strCat=-1&strPrevDate={start_dt.strftime('%Y%m%d')}"
        f"&strScrip={scrip_code}&strSearch=P&strToDate={end_dt.strftime('%Y%m%d')}&strType=C"
    )

    payload: Optional[Dict[str, Any]] = None
    # Try requests with backoff, then curl_cffi
    for attempt in range(1, 3):
        try:
            r = requests.get(url, headers=BSE_HEADERS, timeout=15)
            if r.status_code == 200:
                payload = r.json()
                break
        except Exception as exc:
            logger.debug("BSE requests attempt %d failed: %s", attempt, exc)
        time.sleep(1.0 * attempt)

    if payload is None:
        try:
            from curl_cffi import requests as cffi_requests

            r = cffi_requests.get(url, headers=BSE_HEADERS, impersonate="chrome124", timeout=15)
            if r.status_code == 200:
                payload = r.json()
        except Exception as exc:
            logger.warning("BSE API fallback failed for scrip %s: %s", scrip_code, exc)

    if not payload or not isinstance(payload, dict):
        return items

    table = payload.get("Table") or []
    for row in table:
        headline = str(row.get("NEWSSUB") or row.get("HEADLINE") or "").strip()
        if not headline:
            continue
        dt_str = row.get("NEWS_DT") or row.get("DT_TM") or row.get("DissemDT")
        pub_ist = _parse_any_timestamp(dt_str)
        if not pub_ist:
            continue
        attach = str(row.get("ATTACHMENTNAME") or "").strip()
        pdf_url = (
            f"https://www.bseindia.com/xml-data/corpfiling/AttachLive/{attach}"
            if attach
            else "https://www.bseindia.com/stock-share-price/indian-railway-finance-corporation-ltd/irfc/543257/"
        )
        items.append(
            {
                "published_ist": pub_ist,
                "source": "bse_filing",
                "ticker": PRIMARY_TICKER,
                "title": f"[BSE Filing] {headline}",
                "url": pdf_url,
            }
        )
    return items


def fetch_yfinance_basket_news(tickers: List[str]) -> List[Dict[str, Any]]:
    """Collect yfinance news items across all basket tickers (supports legacy & v0.2.50+ schemas)."""
    items: List[Dict[str, Any]] = []
    for ticker in tickers:
        try:
            raw_news = yf.Ticker(ticker).news or []
            for entry in raw_news:
                content = entry.get("content") if isinstance(entry.get("content"), dict) else entry
                title = str(content.get("title") or entry.get("title") or "").strip()
                if not title:
                    continue
                pub_raw = (
                    content.get("pubDate")
                    or content.get("displayTime")
                    or entry.get("providerPublishTime")
                )
                pub_ist = _parse_any_timestamp(pub_raw)
                if not pub_ist:
                    continue
                url = ""
                if isinstance(content.get("canonicalUrl"), dict):
                    url = str(content["canonicalUrl"].get("url", ""))
                elif isinstance(content.get("clickThroughUrl"), dict):
                    url = str(content["clickThroughUrl"].get("url", ""))
                else:
                    url = str(entry.get("link") or "")

                items.append(
                    {
                        "published_ist": pub_ist,
                        "source": f"yfinance:{ticker}",
                        "ticker": ticker,
                        "title": title,
                        "url": url,
                    }
                )
        except Exception as exc:
            logger.debug("yfinance news failed for %s: %s", ticker, exc)
        time.sleep(0.15)
    return items


def collect_all_news(primary_ticker: str = PRIMARY_TICKER) -> pd.DataFrame:
    """Collect, normalize to IST, deduplicate, and save real news & filings to CSV."""
    queries = list(GOOGLE_NEWS_QUERIES)
    sym = primary_ticker.replace(".NS", "").replace(".BO", "")
    if sym.upper() != "IRFC":
        queries.insert(0, f"{sym} share NSE")

    tickers = [primary_ticker] + [t for t in BASKET_TICKERS if t != primary_ticker]

    google_items = fetch_google_news_rss(queries)
    bse_items = fetch_bse_announcements(IRFC_BSE_SCRIP) if sym.upper() == "IRFC" else []
    yf_items = fetch_yfinance_basket_news(tickers)

    all_items = google_items + bse_items + yf_items
    logger.info(
        "Raw news fetched | google=%d | bse=%d | yfinance=%d",
        len(google_items),
        len(bse_items),
        len(yf_items),
    )

    if not all_items:
        # Preserve existing raw file if transient outage happens
        if NEWS_RAW_CSV.exists():
            return pd.read_csv(NEWS_RAW_CSV)
        empty = pd.DataFrame(columns=["published_ist", "source", "ticker", "title", "url"])
        empty.to_csv(NEWS_RAW_CSV, index=False)
        return empty

    df = pd.DataFrame(all_items)

    # Merge with previously collected headlines so historical archive grows cleanly
    if NEWS_RAW_CSV.exists():
        try:
            prev = pd.read_csv(NEWS_RAW_CSV)
            if not prev.empty:
                df = pd.concat([prev, df], ignore_index=True)
        except Exception:
            pass

    df["title"] = df["title"].astype(str).str.strip()
    df = df[df["title"].str.len() > 4].copy()
    df["_norm_key"] = df["title"].map(_norm_title)
    df["_ts"] = pd.to_datetime(df["published_ist"], utc=True, errors="coerce")
    df = df.dropna(subset=["_ts"]).sort_values("_ts", ascending=False)
    df = df.drop_duplicates(subset=["_norm_key"], keep="first")
    df = df.drop(columns=["_norm_key", "_ts"]).reset_index(drop=True)

    df.to_csv(NEWS_RAW_CSV, index=False)
    logger.info("Saved %d deduplicated IST news/filing records to %s", len(df), NEWS_RAW_CSV)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    collect_all_news()
