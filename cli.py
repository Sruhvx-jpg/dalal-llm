#!/usr/bin/env python3
"""Production CLI for the IRFC Share Telemetry & Price Prediction System."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Any, Dict

from src.config import DEFAULT_HORIZON, PRIMARY_TICKER


def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _print_forecast_table(result: Dict[str, Any]) -> None:
    ticker = result["ticker"]
    base = result["base_close"]
    as_of = result["as_of_date"]
    anom = result["anomaly"]
    steps = result["forecasts"]["ensemble"]

    print("\n" + "=" * 92)
    print(
        f" {ticker} NEXT-{len(steps)}D INR CANDLESTICK FORECAST  |  As-Of: {as_of}  |  Last Close: ₹{base:.2f}"
    )
    print(
        f" Regime: {anom['regime']}  |  Anomaly Score: {anom['anomaly_score']:.4f} "
        f"(Unexplained Shock: {anom['unexplained_shock']})  |  Kill-Switch: {anom['kill_switch_status']}"
    )
    print(
        f" Ensemble Weights: {json.dumps(result['weights'])}  |  Chronos: {result.get('chronos_model_id')}"
    )
    print("=" * 92)
    print(
        f"{'Step':<5} {'Date':<12} {'Open (₹)':>10} {'High (₹)':>10} {'Low (₹)':>10} "
        f"{'Close (₹)':>10} {'10th–90th Band (₹)':>21} {'Chg %':>8}"
    )
    print("-" * 92)
    for s in steps:
        chg = (s["close"] / base - 1.0) * 100.0
        band = f"₹{s['q10']:.2f} – ₹{s['q90']:.2f}"
        print(
            f"t+{s['horizon_step']:<3} {s['target_date']:<12} {s['open']:>10.2f} {s['high']:>10.2f} "
            f"{s['low']:>10.2f} {s['close']:>10.2f} {band:>21} {chg:>+7.2f}%"
        )
    print("=" * 92)
    print(f"Saved CSV  -> {result['csv_path']}")
    print(f"Saved Plot -> {result['chart_path']}\n")


def cmd_collect(args: argparse.Namespace) -> None:
    from src.collect.market_data import collect_all_market_data
    from src.collect.news_scraper import collect_all_news
    from src.collect.telemetry_sensors import collect_telemetry_sensors

    collect_all_market_data(primary_ticker=args.ticker)
    collect_telemetry_sensors(ticker=args.ticker, persist_db=True)
    collect_all_news(primary_ticker=args.ticker)


def cmd_curate(args: argparse.Namespace) -> None:
    from src.curate.build_dataset import build_datasets
    from src.curate.curate_news import curate_news

    curate_news(primary_ticker=args.ticker, persist_db=True)
    build_datasets(primary_ticker=args.ticker, horizon=args.horizon)


def cmd_train(args: argparse.Namespace) -> None:
    from src.models.ensemble import fit_ensemble_weights
    from src.train.train_anomaly_guard import train_and_save_anomaly_guard
    from src.train.train_lgbm import train_and_save_lgbm
    from src.train.train_pattern_matcher import train_and_save_pattern_matcher
    from src.train.train_seq_model import train_and_save_seq_model

    # Strict sequential training to respect 4 GB VRAM ceiling
    train_and_save_pattern_matcher(horizon=args.horizon)
    train_and_save_lgbm(primary_ticker=args.ticker, horizon=args.horizon)
    train_and_save_seq_model(primary_ticker=args.ticker, horizon=args.horizon)
    train_and_save_anomaly_guard(horizon=args.horizon)
    fit_ensemble_weights(primary_ticker=args.ticker, horizon=args.horizon)


def cmd_backtest(args: argparse.Namespace) -> None:
    from src.evaluate.backtest import run_backtest

    metrics = run_backtest(primary_ticker=args.ticker, horizon=args.horizon)
    print("\n" + "=" * 86)
    print(f" STRICT OUT-OF-SAMPLE BACKTEST SUMMARY ({metrics['ticker']})")
    print(
        f" Test Slice: {metrics['split']['test_start_date']} -> {metrics['split']['test_end_date']} "
        f"({metrics['split']['n_test']} trading days)"
    )
    print("=" * 86)
    print(f"{'Model':<18} {'MAE (₹)':>10} {'RMSE (₹)':>10} {'MAPE (%)':>10} {'Dir Acc':>10} {'10-90 Cov':>11}")
    print("-" * 86)
    for name in ("ensemble", "lightgbm", "seq_cnn_gru", "chronos3", "pattern_matcher"):
        ov = metrics["models"][name]["overall"]
        print(
            f"{name:<18} {ov['mae_inr']:>10.3f} {ov['rmse_inr']:>10.3f} {ov['mape_pct']:>9.2f}% "
            f"{ov['directional_accuracy_pct']:>9.1f}% {ov['band_10_90_coverage_pct']:>10.1f}%"
        )
    st = metrics["strategy_sanity_check"]
    print("-" * 86)
    print(
        f" Guarded Strategy (net {st['round_trip_cost_pct']}% RT cost): "
        f"{st['strategy_total_return_pct']:+.2f}% (MaxDD {st['strategy_max_drawdown_pct']:.2f}%, "
        f"Sharpe {st['strategy_sharpe']:.2f}, Blocked {st['guard_blocked_days']}d) "
        f"| Buy&Hold: {st['buy_hold_total_return_pct']:+.2f}% (MaxDD {st['buy_hold_max_drawdown_pct']:.2f}%)"
    )
    print("=" * 86 + "\n")


def cmd_predict(args: argparse.Namespace) -> None:
    from src.models.ensemble import run_live_prediction

    result = run_live_prediction(ticker=args.ticker, horizon=args.horizon, persist_db=True)
    _print_forecast_table(result)


def cmd_web(args: argparse.Namespace) -> None:
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parent
    web_dir = root / "src" / "web"
    bin_path = web_dir / "irfc-web"
    if not bin_path.exists():
        subprocess.run(["go", "build", "-o", str(bin_path), "."], cwd=str(web_dir), check=True)
    subprocess.run(
        [str(bin_path), "--host", str(args.host), "--port", str(args.port), "--root", str(root)],
        cwd=str(root),
        check=True,
    )


def cmd_run_all(args: argparse.Namespace) -> None:
    cmd_collect(args)
    cmd_curate(args)
    cmd_train(args)
    cmd_backtest(args)
    cmd_predict(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="IRFC Share Telemetry & Price Prediction CLI")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    p_col = sub.add_parser("collect", help="Pull market data, NSE/fundamental sensors, and news/BSE filings")
    p_col.add_argument("--ticker", default=PRIMARY_TICKER)
    p_col.set_defaults(func=cmd_collect)

    p_cur = sub.add_parser("curate", help="Score news with FinBERT and rebuild curated datasets")
    p_cur.add_argument("--ticker", default=PRIMARY_TICKER)
    p_cur.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    p_cur.set_defaults(func=cmd_curate)

    p_trn = sub.add_parser("train", help="Train and save all models + unknown-value guards")
    p_trn.add_argument("--ticker", default=PRIMARY_TICKER)
    p_trn.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    p_trn.set_defaults(func=cmd_train)

    p_bt = sub.add_parser("backtest", help="Run strict out-of-sample price accuracy backtest")
    p_bt.add_argument("--ticker", default=PRIMARY_TICKER)
    p_bt.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    p_bt.set_defaults(func=cmd_backtest)

    p_prd = sub.add_parser("predict", help="Run sequential 4GB-VRAM inference and log to SQLite")
    p_prd.add_argument("--ticker", default=PRIMARY_TICKER)
    p_prd.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    p_prd.set_defaults(func=cmd_predict)

    p_web = sub.add_parser("web", help="Start local FastAPI + Plotly Telemetry Web App")
    p_web.add_argument("--host", default="0.0.0.0")
    p_web.add_argument("--port", type=int, default=8000)
    p_web.set_defaults(func=cmd_web)

    p_all = sub.add_parser("run-all", help="Run collect -> curate -> train -> backtest -> predict end-to-end")
    p_all.add_argument("--ticker", default=PRIMARY_TICKER)
    p_all.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    p_all.set_defaults(func=cmd_run_all)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(args.verbose)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
