"""Extra stock telemetry sensors: NSE participation, fundamentals, and peer relativity."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from src.collect.market_data import load_daily_market_data, load_intraday_market_data
from src.config import BASKET_TICKERS, INDEX_TICKERS, PRIMARY_TICKER, RAW_DIR
from src.storage.telemetry_db import TelemetryDB

logger = logging.getLogger(__name__)

SNAPSHOT_JSON_PATH = RAW_DIR / "telemetry_snapshot.json"

NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
    "Connection": "keep-alive",
}


def _clean_symbol(ticker: str) -> str:
    return ticker.replace(".NS", "").replace(".BO", "").upper()


def _safe_float(val: Any) -> Optional[float]:
    if val is None or val == "" or val == "-":
        return None
    try:
        if isinstance(val, str):
            val = val.replace(",", "").replace("%", "").strip()
        f = float(val)
        if np.isnan(f) or np.isinf(f):
            return None
        return f
    except Exception:
        return None


def fetch_nse_participation_sensor(ticker: str = PRIMARY_TICKER) -> Dict[str, Any]:
    """Pull NSE delivery %, traded/deliverable volume, VWAP, and 52W high/low proximity.

    Uses curl_cffi Chrome session cookies -> requests fallback -> local daily/intraday fallback.
    """
    symbol = _clean_symbol(ticker)
    result: Dict[str, Any] = {
        "symbol": symbol,
        "delivery_pct": None,
        "traded_volume": None,
        "deliverable_volume": None,
        "vwap": None,
        "week52_high": None,
        "week52_low": None,
        "pct_from_52w_high": None,
        "pct_from_52w_low": None,
        "source": "fallback",
    }

    quote_json: Dict[str, Any] = {}
    trade_json: Dict[str, Any] = {}

    # Attempt 1: Official NSE EOD Full Bhavdata CSV archive (exact Delivery %, Deliverable Qty, VWAP)
    try:
        from datetime import date, timedelta

        today = date.today()
        for offset in range(0, 8):
            dt = today - timedelta(days=offset)
            if dt.weekday() >= 5:
                continue
            ds = dt.strftime("%d%m%Y")
            url = f"https://archives.nseindia.com/products/content/sec_bhavdata_full_{ds}.csv"
            r = requests.get(
                url,
                headers={"User-Agent": NSE_HEADERS["User-Agent"]},
                timeout=10,
            )
            if r.status_code != 200 or symbol not in r.text:
                continue
            lines = r.text.splitlines()
            if not lines:
                continue
            headers = [h.strip() for h in lines[0].split(",")]
            col_idx = {h: idx for idx, h in enumerate(headers)}
            for line in lines[1:]:
                if not line.startswith(f"{symbol},"):
                    continue
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < len(headers):
                    continue
                series = parts[col_idx.get("SERIES", 1)] if "SERIES" in col_idx else "EQ"
                if series != "EQ":
                    continue
                result["vwap"] = _safe_float(parts[col_idx["AVG_PRICE"]]) if "AVG_PRICE" in col_idx else None
                result["traded_volume"] = _safe_float(parts[col_idx["TTL_TRD_QNTY"]]) if "TTL_TRD_QNTY" in col_idx else None
                result["deliverable_volume"] = _safe_float(parts[col_idx["DELIV_QTY"]]) if "DELIV_QTY" in col_idx else None
                result["delivery_pct"] = _safe_float(parts[col_idx["DELIV_PER"]]) if "DELIV_PER" in col_idx else None
                result["bhavdata_date"] = parts[col_idx["DATE1"]] if "DATE1" in col_idx else dt.isoformat()
                result["source"] = "nse_bhavdata"
                break
            if result["delivery_pct"] is not None:
                break
    except Exception as exc:
        logger.debug("NSE bhavdata archive fetch failed for %s: %s", symbol, exc)

    # Attempt 2: curl_cffi with browser TLS impersonation + session warm-up (if bhavdata missed)
    if result["delivery_pct"] is None:
        try:
            from curl_cffi import requests as cffi_requests

            sess = cffi_requests.Session(impersonate="chrome")
            sess.get("https://www.nseindia.com", headers=NSE_HEADERS, timeout=10)
            time.sleep(0.4)
            r1 = sess.get(
                f"https://www.nseindia.com/api/quote-equity?symbol={symbol}",
                headers=NSE_HEADERS,
                timeout=10,
            )
            if r1.status_code == 200:
                quote_json = r1.json()
            r2 = sess.get(
                f"https://www.nseindia.com/api/quote-equity?symbol={symbol}&section=trade_info",
                headers=NSE_HEADERS,
                timeout=10,
            )
            if r2.status_code == 200:
                trade_json = r2.json()
        except Exception as exc:
            logger.debug("curl_cffi NSE fetch failed for %s: %s", symbol, exc)

    # Parse NSE payloads if available
    if quote_json:
        pinfo = quote_json.get("priceInfo", {}) or {}
        whl = pinfo.get("weekHighLow", {}) or {}
        result["vwap"] = _safe_float(pinfo.get("vwap"))
        result["week52_high"] = _safe_float(whl.get("max"))
        result["week52_low"] = _safe_float(whl.get("min"))
        result["source"] = "nse_api"

    if trade_json:
        sec_dp = trade_json.get("securityWiseDP", {}) or {}
        result["delivery_pct"] = _safe_float(sec_dp.get("deliveryToTradedQuantity"))
        result["traded_volume"] = _safe_float(sec_dp.get("quantityTraded"))
        result["deliverable_volume"] = _safe_float(sec_dp.get("deliveryQuantity"))
        if result["delivery_pct"] is not None:
            result["source"] = "nse_api"

    # Graceful fallback/enrichment from local OHLCV parquet files
    daily = load_daily_market_data(ticker)
    intraday = load_intraday_market_data(ticker)

    last_close: Optional[float] = None
    if not daily.empty:
        last_close = float(daily["Close"].iloc[-1])
        tail_252 = daily.tail(252)
        if result["week52_high"] is None:
            result["week52_high"] = round(float(tail_252["High"].max()), 2)
        if result["week52_low"] is None:
            result["week52_low"] = round(float(tail_252["Low"].min()), 2)
        if result["traded_volume"] is None:
            result["traded_volume"] = float(daily["Volume"].iloc[-1])

    if result["vwap"] is None:
        if not intraday.empty:
            # Compute latest session intraday VWAP
            last_day = intraday.index.normalize().max()
            sess_bars = intraday[intraday.index.normalize() == last_day]
            tp = (sess_bars["High"] + sess_bars["Low"] + sess_bars["Close"]) / 3.0
            vol = sess_bars["Volume"].fillna(0.0)
            if vol.sum() > 0:
                result["vwap"] = round(float((tp * vol).sum() / vol.sum()), 2)
        if result["vwap"] is None and not daily.empty:
            last_row = daily.iloc[-1]
            result["vwap"] = round(
                float((last_row["High"] + last_row["Low"] + last_row["Close"]) / 3.0), 2
            )

    if last_close and result["week52_high"]:
        result["pct_from_52w_high"] = round((last_close / result["week52_high"] - 1.0) * 100.0, 2)
    if last_close and result["week52_low"]:
        result["pct_from_52w_low"] = round((last_close / result["week52_low"] - 1.0) * 100.0, 2)

    return result


def fetch_fundamental_snapshot_sensor(ticker: str = PRIMARY_TICKER) -> Dict[str, Any]:
    """Pull P/E, P/B, ROE, Market Cap, Debt/Equity, Dividend Yield, and quarterly ratios."""
    out: Dict[str, Any] = {
        "pe_ratio": None,
        "pb_ratio": None,
        "roe": None,
        "market_cap": None,
        "debt_to_equity": None,
        "dividend_yield": None,
        "quarterly_revenue": None,
        "quarterly_net_profit": None,
        "quarterly_finance_cost": None,
        "net_profit_margin_pct": None,
        "finance_cost_to_revenue_pct": None,
        "latest_quarter": None,
        "source": "yfinance",
    }

    try:
        tk = yf.Ticker(ticker)
        info = tk.info or {}

        out["pe_ratio"] = _safe_float(info.get("trailingPE") or info.get("forwardPE"))
        out["pb_ratio"] = _safe_float(info.get("priceToBook"))
        roe = _safe_float(info.get("returnOnEquity"))
        out["roe"] = round(roe * 100.0, 2) if roe is not None and abs(roe) <= 2.0 else roe
        out["market_cap"] = _safe_float(info.get("marketCap"))

        dte = _safe_float(info.get("debtToEquity"))
        # yfinance reports debtToEquity as percentage (e.g. 850.0 -> 8.50x)
        if dte is not None and dte > 30.0:
            dte = round(dte / 100.0, 2)
        out["debt_to_equity"] = dte

        div = _safe_float(info.get("dividendYield"))
        if div is not None:
            # yfinance sometimes gives 0.012 or 1.2; normalize to percentage
            out["dividend_yield"] = round(div * 100.0, 2) if div < 0.25 else round(div, 2)

        # Quarterly income statement ratios
        try:
            qis = tk.quarterly_income_stmt
            if qis is not None and not qis.empty:
                latest_col = qis.columns[0]
                out["latest_quarter"] = str(latest_col)[:10]
                idx_lower = {str(k).lower(): k for k in qis.index}

                def _find_line(candidates: List[str]) -> Optional[float]:
                    for cand in candidates:
                        for low, orig in idx_lower.items():
                            if cand in low:
                                val = _safe_float(qis.loc[orig, latest_col])
                                if val is not None:
                                    return val
                    return None

                rev = _find_line(["total revenue", "operating revenue", "interest income"])
                net_inc = _find_line(["net income", "net income common stockholders"])
                fin_cost = _find_line(["interest expense", "finance cost", "non operating interest"])

                out["quarterly_revenue"] = rev
                out["quarterly_net_profit"] = net_inc
                out["quarterly_finance_cost"] = fin_cost
                if rev and rev != 0:
                    if net_inc is not None:
                        out["net_profit_margin_pct"] = round((net_inc / rev) * 100.0, 2)
                    if fin_cost is not None:
                        out["finance_cost_to_revenue_pct"] = round((abs(fin_cost) / rev) * 100.0, 2)
        except Exception as exc:
            logger.debug("Quarterly income statement parse skipped for %s: %s", ticker, exc)

        # Compute Debt/Equity from balance sheet if missing
        if out["debt_to_equity"] is None:
            try:
                bs = tk.balance_sheet
                if bs is not None and not bs.empty:
                    col = bs.columns[0]
                    idx_lower = {str(k).lower(): k for k in bs.index}
                    debt = None
                    eq = None
                    for low, orig in idx_lower.items():
                        if "total debt" in low and debt is None:
                            debt = _safe_float(bs.loc[orig, col])
                        if ("stockholders equity" in low or "total equity" in low) and eq is None:
                            eq = _safe_float(bs.loc[orig, col])
                    if debt is not None and eq and eq != 0:
                        out["debt_to_equity"] = round(debt / eq, 2)
            except Exception:
                pass
    except Exception as exc:
        logger.warning("Fundamental sensor fallback for %s: %s", ticker, exc)
        out["source"] = "fallback"

    return out


def compute_peer_relativity_sensor(primary_ticker: str = PRIMARY_TICKER) -> Dict[str, Any]:
    """Compute 1D, 5D, and 20D performance and spreads of primary ticker vs indices & peers."""
    primary_df = load_daily_market_data(primary_ticker)
    if primary_df.empty or len(primary_df) < 22:
        return {"primary_returns": {}, "peers": []}

    def _rets(df: pd.DataFrame) -> Dict[str, Optional[float]]:
        if df.empty or len(df) < 2:
            return {"1d": None, "5d": None, "20d": None}
        c = df["Close"].astype(float)
        r1 = (c.iloc[-1] / c.iloc[-2] - 1.0) * 100.0 if len(c) >= 2 else None
        r5 = (c.iloc[-1] / c.iloc[-6] - 1.0) * 100.0 if len(c) >= 6 else None
        r20 = (c.iloc[-1] / c.iloc[-21] - 1.0) * 100.0 if len(c) >= 21 else None
        return {
            "1d": round(float(r1), 2) if r1 is not None else None,
            "5d": round(float(r5), 2) if r5 is not None else None,
            "20d": round(float(r20), 2) if r20 is not None else None,
        }

    prim = _rets(primary_df)
    peers: List[Dict[str, Any]] = []
    targets = ["^NSEI", "^CNXPSE"] + [t for t in BASKET_TICKERS if t != primary_ticker]

    for peer in targets:
        df = load_daily_market_data(peer)
        if df.empty:
            continue
        pr = _rets(df)
        label = (
            "Nifty 50"
            if peer == "^NSEI"
            else "Nifty PSE"
            if peer == "^CNXPSE"
            else peer.replace(".NS", "")
        )
        peers.append(
            {
                "ticker": peer,
                "label": label,
                "ret_1d": pr["1d"],
                "ret_5d": pr["5d"],
                "ret_20d": pr["20d"],
                "spread_1d": round(prim["1d"] - pr["1d"], 2)
                if prim["1d"] is not None and pr["1d"] is not None
                else None,
                "spread_5d": round(prim["5d"] - pr["5d"], 2)
                if prim["5d"] is not None and pr["5d"] is not None
                else None,
                "spread_20d": round(prim["20d"] - pr["20d"], 2)
                if prim["20d"] is not None and pr["20d"] is not None
                else None,
            }
        )

    return {
        "primary_ticker": primary_ticker,
        "as_of_date": primary_df.index[-1].strftime("%Y-%m-%d"),
        "primary_returns": prim,
        "peers": peers,
    }


def collect_telemetry_sensors(
    ticker: str = PRIMARY_TICKER, persist_db: bool = True
) -> Dict[str, Any]:
    """Run all three telemetry sensors, save JSON, and persist snapshot into SQLite."""
    nse = fetch_nse_participation_sensor(ticker)
    fundamentals = fetch_fundamental_snapshot_sensor(ticker)
    peer_rel = compute_peer_relativity_sensor(ticker)

    daily = load_daily_market_data(ticker)
    vix_df = load_daily_market_data("^INDIAVIX")

    close_price = float(daily["Close"].iloc[-1]) if not daily.empty else None
    day_chg_pct = (
        round((float(daily["Close"].iloc[-1]) / float(daily["Close"].iloc[-2]) - 1.0) * 100.0, 2)
        if len(daily) >= 2
        else 0.0
    )
    vol_ratio = None
    if len(daily) >= 20:
        sma20 = float(daily["Volume"].tail(20).mean())
        vol_ratio = round(float(daily["Volume"].iloc[-1]) / sma20, 2) if sma20 > 0 else 1.0

    as_of_date = daily.index[-1].strftime("%Y-%m-%d") if not daily.empty else datetime.now().strftime("%Y-%m-%d")
    india_vix = round(float(vix_df["Close"].iloc[-1]), 2) if not vix_df.empty else None

    snapshot: Dict[str, Any] = {
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "ticker": ticker,
        "as_of_date": as_of_date,
        "close_price": round(close_price, 2) if close_price is not None else None,
        "day_change_pct": day_chg_pct,
        "volume_ratio": vol_ratio,
        "delivery_pct": nse.get("delivery_pct"),
        "vwap": nse.get("vwap"),
        "week52_high": nse.get("week52_high"),
        "week52_low": nse.get("week52_low"),
        "india_vix": india_vix,
        "pe_ratio": fundamentals.get("pe_ratio"),
        "pb_ratio": fundamentals.get("pb_ratio"),
        "roe": fundamentals.get("roe"),
        "market_cap": fundamentals.get("market_cap"),
        "debt_to_equity": fundamentals.get("debt_to_equity"),
        "dividend_yield": fundamentals.get("dividend_yield"),
        "nse_participation": nse,
        "fundamentals": fundamentals,
        "peer_spreads": peer_rel,
    }

    SNAPSHOT_JSON_PATH.write_text(json.dumps(snapshot, indent=2, default=str), encoding="utf-8")

    if persist_db:
        db = TelemetryDB()
        db.insert_snapshot(snapshot)

    logger.info(
        "Sensors collected for %s | close=₹%s | delivery=%s%% (%s) | VIX=%s | peers=%d",
        ticker,
        snapshot["close_price"],
        snapshot["delivery_pct"],
        nse.get("source"),
        india_vix,
        len(peer_rel.get("peers", [])),
    )
    return snapshot


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    collect_telemetry_sensors()
