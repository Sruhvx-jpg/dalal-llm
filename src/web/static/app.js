let DATA = null;
let ACTIVE_TF = "1M";
let CHART_MODE = "line"; // "line" | "candle"
let SHOW_FORECAST = true;
let IS_FULLSCREEN = false;
let ACTIVE_MODEL = "ensemble";
let ACTIVE_PEER_WINDOW = "1d";

const MODEL_LABELS = {
  ensemble: "Ensemble",
  lightgbm: "LightGBM",
  seq_cnn_gru: "1D-CNN+GRU",
  chronos3: "Chronos-3",
  pattern_matcher: "Pattern",
};

const TF_DAYS = {
  "1M": 22,
  "3M": 63,
  "6M": 126,
  "1Y": 252,
  "3Y": 756,
  ALL: 99999,
};

function fmt(v, d = 2, suffix = "") {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "N/A";
  return `${Number(v).toFixed(d)}${suffix}`;
}

function fmtCap(v) {
  if (!v) return "N/A";
  const cr = Number(v) / 1e7;
  return cr >= 1000 ? `₹${(cr / 1000).toFixed(1)}K Cr` : `₹${cr.toFixed(0)} Cr`;
}

function getTimeframeSeries(tf) {
  const daily = (DATA && DATA.history) || [];
  const intra = (DATA && DATA.intraday) || [];
  if (!daily.length) return { series: [], refClose: 0, isIntraday: false };

  const lastDaily = daily[daily.length - 1];
  const prevDaily = daily.length >= 2 ? daily[daily.length - 2] : lastDaily;

  if (tf === "1D") {
    if (intra.length) {
      const lastDay = intra[intra.length - 1].day;
      const dayBars = intra.filter((b) => b.day === lastDay);
      if (dayBars.length >= 2) {
        return { series: dayBars, refClose: prevDaily.close, isIntraday: true };
      }
    }
    return { series: daily.slice(-2), refClose: prevDaily.close, isIntraday: false };
  }

  if (tf === "1W") {
    if (intra.length >= 10) {
      const refIdx = Math.max(0, daily.length - 6);
      return { series: intra, refClose: daily[refIdx].close, isIntraday: true };
    }
    const sl = daily.slice(-6);
    return { series: sl, refClose: sl[0].close, isIntraday: false };
  }

  const count = TF_DAYS[tf] || 22;
  const sl = daily.slice(-Math.min(daily.length, count));
  const refIdx = Math.max(0, daily.length - sl.length - 1);
  const refClose = tf === "ALL" ? sl[0].close : daily[refIdx].close;
  return { series: sl, refClose, isIntraday: false };
}

function renderTopBadges() {
  const a = (DATA && DATA.anomaly) || {};
  const regime = a.regime || "CALM";
  const rEl = document.getElementById("regimeBadge");
  rEl.textContent = regime;
  rEl.className = `pill ${regime.includes("PANIC") ? "danger" : regime === "TRENDING" ? "warn" : "ok"}`;

  const aEl = document.getElementById("anomalyBadge");
  if (a.unexplained_shock) {
    aEl.textContent = "SHOCK";
    aEl.className = "pill danger";
  } else {
    aEl.textContent = "NORMAL";
    aEl.className = "pill ok";
  }

  const kEl = document.getElementById("killSwitchBadge");
  kEl.textContent = a.kill_switch_triggered ? "HIGH UNCERTAINTY" : "GUARD NOMINAL";
  kEl.className = `pill ${a.kill_switch_triggered ? "danger" : "ok"}`;
}

function getForecastForTimeframe(tf) {
  const hf = (DATA && DATA.horizon_forecasts) || {};
  // For 1D & 1W, respect the selected model tab if user switches models; for >=1M use multi-horizon Chronos-3 stitched with Ensemble
  const shortSteps = (DATA && DATA.forecasts && DATA.forecasts[ACTIVE_MODEL]) || (DATA && DATA.forecasts && DATA.forecasts.ensemble) || [];
  if (tf === "1D" && shortSteps.length) return shortSteps.slice(0, 1);
  if (tf === "1W" && shortSteps.length) return shortSteps.slice(0, 5);
  if (Array.isArray(hf[tf]) && hf[tf].length) return hf[tf];
  return shortSteps;
}

function aggregateOHLC(bars, bucketSize) {
  if (bucketSize <= 1 || bars.length <= bucketSize) return bars;
  const out = [];
  for (let i = 0; i < bars.length; i += bucketSize) {
    const chunk = bars.slice(i, i + bucketSize);
    out.push({
      date: chunk[chunk.length - 1].date,
      open: chunk[0].open,
      high: Math.max(...chunk.map((b) => b.high)),
      low: Math.min(...chunk.map((b) => b.low)),
      close: chunk[chunk.length - 1].close,
    });
  }
  return out;
}

function renderHeroAndChart() {
  const { series, refClose, isIntraday } = getTimeframeSeries(ACTIVE_TF);
  if (!series.length) return;

  const lastBar = series[series.length - 1];
  const liveOverride = DATA && DATA.vitals && DATA.vitals.close_price ? Number(DATA.vitals.close_price) : Number(lastBar.close);
  const lastClose = liveOverride;
  const diff = lastClose - Number(refClose);
  const pct = refClose > 0 ? (diff / refClose) * 100 : 0;
  const isUp = diff >= 0;
  const lineColor = isUp ? "#00d09c" : "#eb5b3c";

  // Update Groww-style Hero Header (+ Fullscreen Header)
  document.getElementById("livePrice").textContent = `₹${lastClose.toFixed(2)}`;
  const chgText = `${isUp ? "+" : ""}₹${diff.toFixed(2)} (${isUp ? "+" : ""}${pct.toFixed(2)}%)`;
  const chgEl = document.getElementById("periodChange");
  chgEl.textContent = chgText;
  chgEl.className = `hero-change ${isUp ? "pos" : "neg"}`;
  document.getElementById("periodLabel").textContent = ACTIVE_TF;
  const lm = DATA.live_meta || {};
  const tsText = lm.live
    ? `● LIVE · Market ${lm.market_time_ist} · Synced ${lm.fetched_at_ist}`
    : `As of ${(DATA.vitals && DATA.vitals.as_of_date) || lastBar.date}`;
  document.getElementById("asOfDate").textContent = tsText;

  const fsPrice = document.getElementById("fsPrice");
  const fsChange = document.getElementById("fsChange");
  if (fsPrice) fsPrice.textContent = `₹${lastClose.toFixed(2)}`;
  if (fsChange) {
    fsChange.textContent = `${chgText} · ${ACTIVE_TF}`;
    fsChange.className = `fs-change ${isUp ? "pos-text" : "neg-text"}`;
  }

  // Highlight active timeframe pill with green/red based on return
  document.querySelectorAll("#tfButtons .tf-btn").forEach((btn) => {
    const active = btn.dataset.tf === ACTIVE_TF;
    btn.classList.toggle("active", active);
    btn.classList.toggle("neg-tf", active && !isUp);
  });

  // Keep candlesticks clean & readable on long horizons via proper OHLC bucketing
  let plotSeries = series;
  let candleBucket = 1;
  if (ACTIVE_TF === "3Y") candleBucket = 5;
  else if (ACTIVE_TF === "ALL") candleBucket = CHART_MODE === "candle" ? 10 : 5;
  else if (ACTIVE_TF === "1Y" && CHART_MODE === "candle") candleBucket = 5;
  else if (ACTIVE_TF === "6M" && CHART_MODE === "candle") candleBucket = 2;

  if (candleBucket > 1) {
    plotSeries = aggregateOHLC(series, candleBucket);
  }

  const xVals = plotSeries.map((b) => b.date);
  const traces = [];

  if (CHART_MODE === "line") {
    traces.push({
      type: "scatter",
      mode: "lines",
      name: "IRFC.NS",
      x: xVals,
      y: plotSeries.map((b) => b.close),
      line: { color: lineColor, width: 2 },
      hovertemplate: "%{x}<br><b>₹%{y:.2f}</b><extra></extra>",
    });
  } else {
    traces.push({
      type: "candlestick",
      name: "IRFC.NS",
      x: xVals,
      open: plotSeries.map((b) => b.open),
      high: plotSeries.map((b) => b.high),
      low: plotSeries.map((b) => b.low),
      close: plotSeries.map((b) => b.close),
      increasing: { line: { color: "#00d09c" }, fillcolor: "#00d09c" },
      decreasing: { line: { color: "#eb5b3c" }, fillcolor: "#eb5b3c" },
    });
  }

  // Dotted baseline at reference price (classic Groww cue)
  const shapes = [
    {
      type: "line",
      xref: "paper",
      x0: 0,
      x1: 1,
      yref: "y",
      y0: refClose,
      y1: refClose,
      line: { color: "#333333", width: 1, dash: "dot" },
    },
  ];

  // Stitch timeframe-matched forecast onto EVERY timeframe (1D, 1W, 1M, 3M, 6M, 1Y, 3Y, ALL)
  const rawFut = getForecastForTimeframe(ACTIVE_TF);
  const fut = CHART_MODE === "candle" && rawFut.length > 40
    ? aggregateOHLC(
        rawFut.map((s) => ({ date: s.target_date, open: s.open, high: s.high, low: s.low, close: s.close, q10: s.q10, q90: s.q90 })),
        Math.ceil(rawFut.length / 26)
      ).map((b, idx, arr) => {
        const srcIdx = Math.min(rawFut.length - 1, Math.round((idx / Math.max(1, arr.length - 1)) * (rawFut.length - 1)));
        return { ...b, target_date: b.date, q10: rawFut[srcIdx].q10, q90: rawFut[srcIdx].q90 };
      })
    : rawFut;
  if (SHOW_FORECAST && fut.length) {
    let fDates = fut.map((s) => s.target_date);
    let fOpens = fut.map((s) => s.open);
    let fHighs = fut.map((s) => s.high);
    let fLows = fut.map((s) => s.low);
    let fCloses = fut.map((s) => s.close);
    let fQ10 = fut.map((s) => s.q10);
    let fQ90 = fut.map((s) => s.q90);

    // On 1D intraday, expand the t+1 forecast into a clean next-session visual path (Open -> Mid -> Close)
    if (ACTIVE_TF === "1D" && fut.length === 1) {
      const s = fut[0];
      const midPx = Number(((s.open + s.close) / 2).toFixed(2));
      const midQ10 = Number(((lastClose + s.q10) / 2).toFixed(2));
      const midQ90 = Number(((lastClose + s.q90) / 2).toFixed(2));
      fDates = [`${s.target_date} 09:30`, `${s.target_date} 12:30`, `${s.target_date} 15:30`];
      fOpens = [s.open, s.open, midPx];
      fHighs = [Math.max(s.open, s.high), s.high, s.high];
      fLows = [Math.min(s.open, s.low), s.low, s.low];
      fCloses = [s.open, midPx, s.close];
      fQ10 = [midQ10, s.q10, s.q10];
      fQ90 = [midQ90, s.q90, s.q90];
    }

    const anchorX = plotSeries[plotSeries.length - 1].date;
    const coneX = [anchorX, ...fDates];

    traces.push(
      {
        type: "scatter",
        mode: "lines",
        x: coneX,
        y: [lastClose, ...fQ90],
        line: { color: "rgba(255,255,255,0.22)", width: 1 },
        showlegend: false,
        hoverinfo: "skip",
      },
      {
        type: "scatter",
        mode: "lines",
        name: "10–90% Band",
        x: coneX,
        y: [lastClose, ...fQ10],
        fill: "tonexty",
        fillcolor: "rgba(255,255,255,0.09)",
        line: { color: "rgba(255,255,255,0.22)", width: 1 },
        hoverinfo: "skip",
      }
    );

    if (CHART_MODE === "line" || ACTIVE_TF === "1D") {
      traces.push({
        type: "scatter",
        mode: fut.length <= 10 ? "lines+markers" : "lines",
        name: `${ACTIVE_TF} Forecast`,
        x: [anchorX, ...fDates],
        y: [lastClose, ...fCloses],
        line: { color: "#ffffff", width: 2, dash: "dot" },
        marker: { size: 4, color: "#ffffff" },
        hovertemplate: "%{x}<br>Pred <b>₹%{y:.2f}</b><extra></extra>",
      });
    } else {
      traces.push({
        type: "candlestick",
        name: `${ACTIVE_TF} Forecast`,
        x: fDates,
        open: fOpens,
        high: fHighs,
        low: fLows,
        close: fCloses,
        increasing: { line: { color: "#ffffff" }, fillcolor: "#525252" },
        decreasing: { line: { color: "#a3a3a3" }, fillcolor: "#262626" },
      });
    }
  }

  const layout = {
    paper_bgcolor: "#000000",
    plot_bgcolor: "#000000",
    font: { color: "#808080", family: "JetBrains Mono, monospace", size: 11 },
    margin: { l: 48, r: 14, t: 10, b: 28 },
    showlegend: false,
    hovermode: "x unified",
    hoverlabel: { bgcolor: "#111111", bordercolor: "#333333", font: { color: "#ffffff", size: 11 } },
    xaxis: {
      type: "category",
      rangeslider: { visible: false },
      showgrid: false,
      nticks: 8,
      tickcolor: "#222222",
    },
    yaxis: {
      gridcolor: "#141414",
      zeroline: false,
      tickprefix: "₹",
    },
    shapes,
  };

  Plotly.react("mainChart", traces, layout, { responsive: true, displayModeBar: IS_FULLSCREEN });
}

function setChartFullscreen(enable) {
  IS_FULLSCREEN = Boolean(enable);
  const box = document.getElementById("chartBox");
  const btn = document.getElementById("expandChartBtn");
  box.classList.toggle("fullscreen", IS_FULLSCREEN);
  document.body.style.overflow = IS_FULLSCREEN ? "hidden" : "";
  if (btn) btn.textContent = IS_FULLSCREEN ? "Exit ✕" : "Expand ⛶";
  renderHeroAndChart();
  requestAnimationFrame(() => Plotly.Plots.resize("mainChart"));
}

function renderOverview() {
  const v = DATA.vitals || {};
  const hist = DATA.history || [];
  const last = hist[hist.length - 1] || {};

  // Performance bars (Today's Low/High & 52W Low/High)
  const dLo = Number(v.day_low || last.low || v.close_price || 0);
  const dHi = Number(v.day_high || last.high || v.close_price || 0);
  const cPx = Number(v.close_price || last.close || 0);
  const wLo = Number(v.week52_low || dLo);
  const wHi = Number(v.week52_high || dHi);

  document.getElementById("dayLow").textContent = `₹${dLo.toFixed(2)}`;
  document.getElementById("dayHigh").textContent = `₹${dHi.toFixed(2)}`;
  document.getElementById("w52Low").textContent = `₹${wLo.toFixed(2)}`;
  document.getElementById("w52High").textContent = `₹${wHi.toFixed(2)}`;

  const dayPct = dHi > dLo ? Math.max(0, Math.min(100, ((cPx - dLo) / (dHi - dLo)) * 100)) : 50;
  const w52Pct = wHi > wLo ? Math.max(0, Math.min(100, ((cPx - wLo) / (wHi - wLo)) * 100)) : 50;
  document.getElementById("dayDot").style.left = `${dayPct}%`;
  document.getElementById("w52Dot").style.left = `${w52Pct}%`;

  const prevClose = hist.length >= 2 ? hist[hist.length - 2].close : cPx;
  document.getElementById("perfStats").innerHTML = [
    ["Open", `₹${fmt(last.open)}`],
    ["Prev. Close", `₹${fmt(prevClose)}`],
    ["VWAP", `₹${fmt(v.vwap)}`],
    ["Delivery %", fmt(v.delivery_pct, 2, "%")],
  ]
    .map(([l, val]) => `<div class="kv-item"><span class="kv-label">${l}</span><span class="kv-val">${val}</span></div>`)
    .join("");

  document.getElementById("quarterLabel").textContent = v.latest_quarter ? `QTR ${v.latest_quarter}` : "";

  const kvs = [
    ["Market Cap", fmtCap(v.market_cap)],
    ["P/E Ratio", fmt(v.pe_ratio, 2)],
    ["P/B Ratio", fmt(v.pb_ratio, 2)],
    ["ROE", fmt(v.roe, 2, "%")],
    ["Debt to Equity", fmt(v.debt_to_equity, 2)],
    ["Div Yield", fmt(v.dividend_yield, 2, "%")],
    ["Net Margin", fmt(v.net_profit_margin_pct, 1, "%")],
    ["India VIX", fmt(v.india_vix, 2)],
    ["RSI (14)", fmt(v.rsi_14, 1)],
    ["ADX (14)", fmt(v.adx_14, 1)],
    ["MACD (%)", fmt(v.macd != null ? v.macd * 100 : null, 2, "%")],
    ["Vol Ratio (20D)", fmt(v.volume_ratio, 2, "x")],
  ];

  document.getElementById("vitalsGrid").innerHTML = kvs
    .map(([l, val]) => `<div class="kv-item"><span class="kv-label">${l}</span><span class="kv-val">${val}</span></div>`)
    .join("");
}

function renderSidebar() {
  const baseClose = Number((DATA.forecast_meta && DATA.forecast_meta.base_close) || (DATA.vitals && DATA.vitals.close_price) || 0);
  const steps = getForecastForTimeframe(ACTIVE_TF);
  if (!steps.length) return;

  const lastStep = steps[steps.length - 1];
  const chg = baseClose > 0 ? ((lastStep.close / baseClose - 1) * 100) : 0;
  document.getElementById("sideTitle").textContent = `${ACTIVE_TF} Forecast`;
  document.getElementById("sideModelTag").textContent =
    ACTIVE_TF === "1D" || ACTIVE_TF === "1W" ? MODEL_LABELS[ACTIVE_MODEL] || "Ensemble" : "Ensemble + Chronos-3";
  document.getElementById("sideTargetLabel").textContent = `Target (${lastStep.target_date})`;
  document.getElementById("sideTargetPrice").textContent = `₹${fmt(lastStep.close)}`;
  const chgEl = document.getElementById("sideTargetChg");
  chgEl.textContent = `${chg >= 0 ? "+" : ""}${chg.toFixed(2)}%`;
  chgEl.className = `side-target-chg ${chg >= 0 ? "pos-text" : "neg-text"}`;
  document.getElementById("sideBand").textContent = `10–90% Band (${ACTIVE_TF}): ₹${fmt(lastStep.q10)} – ₹${fmt(lastStep.q90)}`;

  // Show up to 5 evenly-spaced checkpoint rows for long horizons, or all rows for <=5 steps
  let displaySteps = steps;
  if (steps.length > 5) {
    const idxs = [0, 1, 2, 3, 4].map((k) => Math.round((k * (steps.length - 1)) / 4));
    const unique = [...new Set(idxs)];
    displaySteps = unique.map((i) => steps[i]);
  }

  document.getElementById("sideForecastList").innerHTML = displaySteps
    .map((s) => {
      const sc = baseClose > 0 ? ((s.close / baseClose - 1) * 100) : 0;
      const dateLbl = ACTIVE_TF === "3Y" || ACTIVE_TF === "ALL" || ACTIVE_TF === "1Y" ? s.target_date : s.target_date.slice(5);
      return `
        <div class="side-row">
          <span style="color:#808080">${dateLbl}</span>
          <span class="bold-text">₹${fmt(s.close)}</span>
          <span class="${sc >= 0 ? "pos-text" : "neg-text"}">${sc >= 0 ? "+" : ""}${sc.toFixed(2)}%</span>
        </div>`;
    })
    .join("");

  const ov = (DATA.backtest_metrics && DATA.backtest_metrics.models && DATA.backtest_metrics.models.ensemble && DATA.backtest_metrics.models.ensemble.overall) || {};
  const st = (DATA.backtest_metrics && DATA.backtest_metrics.strategy_sanity_check) || {};
  document.getElementById("sideMetrics").innerHTML = [
    ["OOS MAE", `₹${fmt(ov.mae_inr)}`],
    ["10–90% Cov", fmt(ov.band_10_90_coverage_pct, 1, "%")],
    ["Dir Acc", fmt(ov.directional_accuracy_pct, 1, "%")],
    ["Guarded Ret", st.strategy_total_return_pct != null ? `${st.strategy_total_return_pct >= 0 ? "+" : ""}${st.strategy_total_return_pct}%` : "N/A"],
  ]
    .map(([l, val]) => `<div class="kv-item"><span class="kv-label">${l}</span><span class="kv-val">${val}</span></div>`)
    .join("");
}

function renderForecastSection() {
  const baseClose = Number((DATA.forecast_meta && DATA.forecast_meta.base_close) || (DATA.vitals && DATA.vitals.close_price) || 0);
  const steps = (DATA.forecasts && DATA.forecasts[ACTIVE_MODEL]) || [];
  const tbody = document.querySelector("#forecastTable tbody");
  tbody.innerHTML = steps
    .map((s) => {
      const chg = baseClose > 0 ? ((s.close / baseClose - 1) * 100) : 0;
      return `<tr>
        <td class="bold-text">t+${s.horizon_step}</td>
        <td>${s.target_date}</td>
        <td>₹${fmt(s.open)}</td>
        <td class="pos-text">₹${fmt(s.high)}</td>
        <td class="neg-text">₹${fmt(s.low)}</td>
        <td class="bold-text">₹${fmt(s.close)}</td>
        <td>₹${fmt(s.q10)} – ₹${fmt(s.q90)}</td>
        <td class="${chg >= 0 ? "pos-text" : "neg-text"}">${chg >= 0 ? "+" : ""}${chg.toFixed(2)}%</td>
      </tr>`;
    })
    .join("");

  const weights = (DATA.forecast_meta && DATA.forecast_meta.weights) || {};
  const btModels = (DATA.backtest_metrics && DATA.backtest_metrics.models) || {};
  document.querySelector("#modelBreakdownTable tbody").innerHTML = [
    "ensemble",
    "lightgbm",
    "seq_cnn_gru",
    "chronos3",
    "pattern_matcher",
  ]
    .map((m) => {
      const ms = (DATA.forecasts && DATA.forecasts[m]) || [];
      const ov = (btModels[m] && btModels[m].overall) || {};
      const wStr = m === "ensemble" ? "100%" : weights[m] != null ? `${(weights[m] * 100).toFixed(1)}%` : "--";
      return `<tr>
        <td class="${m === "ensemble" ? "bold-text" : ""}">${MODEL_LABELS[m]}</td>
        <td>${wStr}</td>
        <td>${ms[0] ? `₹${fmt(ms[0].close)}` : "--"}</td>
        <td>${ms[2] ? `₹${fmt(ms[2].close)}` : "--"}</td>
        <td>${ms[4] ? `₹${fmt(ms[4].close)}` : "--"}</td>
        <td>₹${fmt(ov.mae_inr)}</td>
        <td>${fmt(ov.directional_accuracy_pct, 1, "%")}</td>
        <td>${fmt(ov.band_10_90_coverage_pct, 1, "%")}</td>
      </tr>`;
    })
    .join("");

  const oc = DATA.online_correction || {};
  const ls = oc.ledger_stats || {};
  document.getElementById("onlineCorrStatus").textContent =
    `${oc.status || "MONITORING"} · ${ls.stored_forecasts || 0} stored / ${ls.reconciled_rows || 0} reconciled`;

  const b1 = oc.bias_deltas && oc.bias_deltas["1"] != null ? `${(oc.bias_deltas["1"] * 100).toFixed(2)}%` : "0.00%";
  const b5 = oc.bias_deltas && oc.bias_deltas["5"] != null ? `${(oc.bias_deltas["5"] * 100).toFixed(2)}%` : "0.00%";
  document.getElementById("onlineCorrGrid").innerHTML = [
    ["Recent Reconciled MAE", oc.recent_mae_inr ? `₹${fmt(oc.recent_mae_inr)}` : "Pending"],
    ["Recent 10–90% Cov", oc.recent_band_cov_pct ? `${fmt(oc.recent_band_cov_pct, 1, "%")}` : "80.0%"],
    ["Conformal Band Scale", `${fmt(oc.band_scale || 1.0, 2, "x")}`],
    ["EWMA Bias (t+1 / t+5)", `${b1} / ${b5}`],
  ]
    .map(([l, val]) => `<div class="kv-item"><span class="kv-label">${l}</span><span class="kv-val">${val}</span></div>`)
    .join("");

  document.querySelector("#ledgerTable tbody").innerHTML = (oc.reconciliations || [])
    .slice(0, 12)
    .map(
      (r) => `<tr>
      <td>${r.as_of_date}</td>
      <td>${r.target_date}</td>
      <td>t+${r.horizon_step}</td>
      <td>₹${fmt(r.pred_close)}</td>
      <td class="bold-text">₹${fmt(r.actual_close)}</td>
      <td class="${Math.abs(r.error_inr) <= 2 ? "pos-text" : "neg-text"}">${r.error_inr >= 0 ? "+" : ""}${fmt(r.error_inr)}</td>
      <td class="${r.in_band_10_90 ? "pos-text" : "neg-text"}">${r.in_band_10_90 ? "IN" : "OUT"}</td>
    </tr>`
    )
    .join("");

  const meta = DATA.forecast_meta || {};
  document.getElementById("patternWinRate").textContent =
    `1D Win ${fmt(meta.pattern_win_rate_1d_pct, 1, "%")} · 5D Win ${fmt(meta.pattern_win_rate_horizon_pct, 1, "%")}`;
  document.querySelector("#patternTable tbody").innerHTML = (DATA.top_3candle_matches || [])
    .map(
      (m) => `<tr>
      <td class="bold-text">${m.ticker}</td>
      <td>${m.date}</td>
      <td>${(Number(m.similarity) * 100).toFixed(1)}%</td>
      <td>${fmt(m.dtw_dist, 3)}</td>
      <td class="${m.next_1d_ret_pct >= 0 ? "pos-text" : "neg-text"}">${m.next_1d_ret_pct >= 0 ? "+" : ""}${fmt(m.next_1d_ret_pct)}%</td>
      <td class="${m.next_5d_ret_pct >= 0 ? "pos-text" : "neg-text"}">${m.next_5d_ret_pct >= 0 ? "+" : ""}${fmt(m.next_5d_ret_pct)}%</td>
    </tr>`
    )
    .join("");
}

function renderPeerChart() {
  const peers = (DATA.peer_spreads && DATA.peer_spreads.peers) || [];
  if (!peers.length) return;
  const key = `spread_${ACTIVE_PEER_WINDOW}`;
  const sorted = [...peers].sort((a, b) => (b[key] || 0) - (a[key] || 0));
  const vals = sorted.map((p) => p[key] || 0);

  Plotly.react(
    "peerChart",
    [
      {
        type: "bar",
        x: sorted.map((p) => p.label),
        y: vals,
        marker: { color: vals.map((v) => (v >= 0 ? "#00d09c" : "#eb5b3c")) },
        text: vals.map((v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)}%`),
        textposition: "outside",
      },
    ],
    {
      paper_bgcolor: "#0b0b0b",
      plot_bgcolor: "#0b0b0b",
      font: { color: "#808080", family: "JetBrains Mono, monospace", size: 11 },
      margin: { l: 48, r: 14, t: 18, b: 64 },
      yaxis: { title: `IRFC − Peer (${ACTIVE_PEER_WINDOW.toUpperCase()} %)`, gridcolor: "#1a1a1a", zerolinecolor: "#333333" },
      xaxis: { tickangle: -30 },
    },
    { responsive: true, displayModeBar: false }
  );
}

function renderNews() {
  const feed = DATA.news_feed || [];
  document.getElementById("newsCountMeta").textContent = `${feed.length} scored items`;
  document.getElementById("newsFeed").innerHTML = feed
    .map((item) => {
      const score = Number(item.sentiment_score || 0);
      const col = score > 0.1 ? "#00d09c" : score < -0.1 ? "#eb5b3c" : "#666666";
      const pct = Math.min(100, Math.abs(score) * 100);
      const tags = [];
      if (item.is_earnings) tags.push("EARNINGS");
      if (item.is_capex_budget) tags.push("CAPEX");
      if (item.is_ofs_stake) tags.push("OFS");
      if (item.is_rbi_rates) tags.push("RBI");
      if (item.is_order_win) tags.push("ORDER");
      return `
        <div class="news-item">
          <div class="news-top">
            <span>${item.source} · T-Date ${item.trading_date}</span>
            <span>${String(item.published_ist || "").slice(0, 16).replace("T", " ")} IST</span>
          </div>
          <a class="news-title" href="${item.url || "#"}" target="_blank" rel="noopener noreferrer">${item.title}</a>
          <div class="news-bottom">
            <div class="sent-wrap">
              <span style="font-family:var(--mono);font-size:11px;color:${col}">${score >= 0 ? "+" : ""}${score.toFixed(2)}</span>
              <div class="sent-track"><div class="sent-fill" style="width:${pct}%;background:${col}"></div></div>
            </div>
            <div class="tag-row">${tags.map((t) => `<span class="event-tag">${t}</span>`).join("")}</div>
          </div>
        </div>`;
    })
    .join("");
}

async function loadTelemetry() {
  const res = await fetch("/api/telemetry");
  DATA = await res.json();
  renderTopBadges();
  renderHeroAndChart();
  renderOverview();
  renderSidebar();
  renderForecastSection();
  renderNews();
}

// Event bindings
document.getElementById("tfButtons").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-tf]");
  if (!btn || !DATA) return;
  ACTIVE_TF = btn.dataset.tf;
  renderHeroAndChart();
  renderSidebar();
});

document.getElementById("modeLine").addEventListener("click", () => {
  CHART_MODE = "line";
  document.getElementById("modeLine").classList.add("active");
  document.getElementById("modeCandle").classList.remove("active");
  renderHeroAndChart();
});

document.getElementById("modeCandle").addEventListener("click", () => {
  CHART_MODE = "candle";
  document.getElementById("modeCandle").classList.add("active");
  document.getElementById("modeLine").classList.remove("active");
  renderHeroAndChart();
});

document.getElementById("toggleForecast").addEventListener("click", (e) => {
  SHOW_FORECAST = !SHOW_FORECAST;
  e.currentTarget.classList.toggle("active", SHOW_FORECAST);
  renderHeroAndChart();
});

document.getElementById("expandChartBtn").addEventListener("click", () => {
  setChartFullscreen(!IS_FULLSCREEN);
});

document.getElementById("exitFsBtn").addEventListener("click", () => {
  setChartFullscreen(false);
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && IS_FULLSCREEN) setChartFullscreen(false);
  if ((e.key === "f" || e.key === "F") && !e.ctrlKey && !e.metaKey && !e.altKey) {
    const tag = (e.target && e.target.tagName) || "";
    if (tag !== "INPUT" && tag !== "TEXTAREA") setChartFullscreen(!IS_FULLSCREEN);
  }
});

document.getElementById("sectionTabs").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-sec]");
  if (!btn) return;
  const sec = btn.dataset.sec;
  document.querySelectorAll("#sectionTabs .sec-tab").forEach((b) => b.classList.toggle("active", b === btn));
  document.querySelectorAll(".sec-pane").forEach((p) => p.classList.toggle("active", p.id === `pane-${sec}`));
  if (sec === "peers" && DATA) renderPeerChart();
});

document.getElementById("modelTabs").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-model]");
  if (!btn || !DATA) return;
  ACTIVE_MODEL = btn.dataset.model;
  document.querySelectorAll("#modelTabs .mini-tab").forEach((b) => b.classList.toggle("active", b === btn));
  renderForecastSection();
  renderHeroAndChart();
  renderSidebar();
});

document.getElementById("peerToggles").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-window]");
  if (!btn || !DATA) return;
  ACTIVE_PEER_WINDOW = btn.dataset.window;
  document.querySelectorAll("#peerToggles .mini-tab").forEach((b) => b.classList.toggle("active", b === btn));
  renderPeerChart();
});

document.getElementById("refreshBtn").addEventListener("click", async () => {
  const btn = document.getElementById("refreshBtn");
  btn.disabled = true;
  btn.textContent = "Refreshing...";
  try {
    await fetch("/api/refresh", { method: "POST" });
    const poll = setInterval(async () => {
      const st = await (await fetch("/api/refresh/status")).json();
      if (!st.running) {
        clearInterval(poll);
        await loadTelemetry();

// Auto-pull live quote + intraday bars every 30s while tab is visible
setInterval(async () => {
  if (document.hidden || !DATA) return;
  try {
    const res = await fetch("/api/live");
    const payload = await res.json();
    if (!payload.live || !payload.quote) return;
    const q = payload.quote;
    DATA.vitals.close_price = q.live_price;
    if (q.day_high > 0) DATA.vitals.day_high = q.day_high;
    if (q.day_low > 0) DATA.vitals.day_low = q.day_low;
    if (Array.isArray(q.intraday) && q.intraday.length) DATA.intraday = q.intraday;
    DATA.live_meta = {
      live: true,
      source: q.source,
      market_time_ist: q.market_time_ist,
      fetched_at_ist: q.fetched_at_ist,
    };
    renderHeroAndChart();
    renderOverview();
  } catch {
    // Keep existing data on transient network blip
  }
}, 30000);
        btn.disabled = false;
        btn.textContent = "Refresh";
      }
    }, 3000);
  } catch {
    btn.disabled = false;
    btn.textContent = "Refresh";
  }
});

loadTelemetry();

// Auto-pull live quote + intraday bars every 30s while tab is visible
setInterval(async () => {
  if (document.hidden || !DATA) return;
  try {
    const res = await fetch("/api/live");
    const payload = await res.json();
    if (!payload.live || !payload.quote) return;
    const q = payload.quote;
    DATA.vitals.close_price = q.live_price;
    if (q.day_high > 0) DATA.vitals.day_high = q.day_high;
    if (q.day_low > 0) DATA.vitals.day_low = q.day_low;
    if (Array.isArray(q.intraday) && q.intraday.length) DATA.intraday = q.intraday;
    DATA.live_meta = {
      live: true,
      source: q.source,
      market_time_ist: q.market_time_ist,
      fetched_at_ist: q.fetched_at_ist,
    };
    renderHeroAndChart();
    renderOverview();
  } catch {
    // Keep existing data on transient network blip
  }
}, 30000);
