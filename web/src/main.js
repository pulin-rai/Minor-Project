import "./style.css";

const API = "http://localhost:8000";
const $ = (id) => document.getElementById(id);
let result = null;
let activeView = "signal";
let zoomMode = "full";
let currentSeed = 20260930;
let hoverIndex = null;
let lastChartMeta = null;
let resizeObserver;

const controls = [
  ["snr", "snr_db", (v) => `${v} dB`],
  ["dme-snr", "dme_snr_db", (v) => `${v} dB`],
];

function syncLabels() {
  controls.forEach(([id, , format]) => { $(`${id}-value`).textContent = format($(id).value); });
  $("seed-foot").textContent = `Seed: ${currentSeed} · Gold PRNs 1–4`;
}

function query() {
  const params = new URLSearchParams({
    detector: $("detector").value,
    samples: $("samples").value,
    seed: String(currentSeed),
  });
  controls.forEach(([id, key]) => params.set(key, $(id).value));
  params.set("dme_width", "14");
  params.set("dme_spacing", "49");
  if ($("events").value !== "random") params.set("dme_events", $("events").value);
  return params;
}

const pct = (n, digits = 1) => `${(n * 100).toFixed(digits)}%`;
const signedDb = (n) => `${n >= 0 ? "+" : ""}${n.toFixed(2)} dB`;

function renderMetrics(m, rec) {
  const det = rec.detected;
  const removed = Math.max(0, 1 - m.residual_interference_power_ratio);
  const data = [
    ["DME samples found", pct(m.detection_probability), "Injected pulse samples caught", "good"],
    ["False alarms", pct(m.false_alarm_rate, 2), "Clean samples flagged", "watch"],
    ["In-gap NavIC match", pct(m.gap_waveform_match), "Waveform match inside DME gaps", "good"],
    ["DME power removed", pct(removed), "Interference energy suppressed", "good"],
    ["Satellite lock", det.acquisition_success ? `PRN ${det.prn_id} · Locked` : `PRN ${det.prn_id} · Missed`, `Delay err ${det.code_error_chips >= 0 ? "+" : ""}${det.code_error_chips.toFixed(2)} ch`, det.acquisition_success ? "good" : "watch"],
    ["Post-corr SNR", `${m.post_corr_snr_db.toFixed(2)} dB`, `C/N₀ = ${m.effective_cn0_dbhz.toFixed(1)} dB-Hz`, "good"],
    ["SNR gain vs raw", signedDb(m.snr_recovery_db), "Improvement from blanking", m.snr_recovery_db >= 0 ? "good" : "watch"],
    ["Bit & Doppler", `Bit ${det.data_bit > 0 ? "+1" : "−1"} · ${(det.doppler_hz / 1000).toFixed(2)} kHz`, det.bit_match ? "Exact bit recovered" : "Bit flipped", det.bit_match ? "good" : "watch"],
  ];
  $("metrics").innerHTML = data
    .map(([label, value, hint, type]) => `<article class="metric"><span class="metric-label">${label}<i class="metric-info" title="${hint}">i</i></span><strong class="${type}">${value}</strong><small>${hint}</small></article>`)
    .join("");
}

function renderBlindProof(rec) {
  const t = rec.truth;
  const d = rec.detected;
  const items = [
    ["Satellite PRN", `PRN ${t.prn_id}`, `PRN ${d.prn_id}`, d.prn_match],
    ["Code Delay", `${t.code_offset} samples`, `${d.code_offset} samples`, Math.abs(d.code_error_chips) <= 0.5],
    ["Doppler Shift", `${t.doppler_hz >= 0 ? "+" : ""}${t.doppler_hz.toFixed(0)} Hz`, `${d.doppler_hz >= 0 ? "+" : ""}${d.doppler_hz.toFixed(0)} Hz`, Math.abs(d.doppler_error_hz) <= 250],
    ["Nav Data Bit", `${t.data_bit > 0 ? "+1" : "−1"}`, `${d.data_bit > 0 ? "+1" : "−1"}`, d.bit_match],
  ];
  $("blind-proof").hidden = false;
  $("blind-proof").innerHTML = `
    <div class="proof-title">TRANSMITTED VS. RECOVERED PARAMETERS</div>
    <div class="proof-grid">
      ${items.map(([k, tv, dv, ok]) => `
        <div class="proof-cell">
          <span class="proof-key">${k}</span>
          <div class="proof-vals"><span>Sent: <b>${tv}</b></span><span>Found: <b>${dv}</b></span></div>
          <span class="proof-pill ${ok ? "ok" : "miss"}">${ok ? "MATCH" : "MISS"}</span>
        </div>
      `).join("")}
    </div>
  `;
}

function renderSummary(m, detector, rec) {
  const names = { learned: "Learned wavelet CNN", db2: "db2 wavelet", db4: "db4 wavelet", amplitude: "Amplitude threshold" };
  const label = names[detector] || detector;
  const det = rec.detected;
  $("trial-badge").textContent = `${label} · ${zoomMode === "pulse" && activeView !== "recovery" ? "Zoomed on Pulse #1" : "Full trial"}`;
  $("trial-summary").innerHTML = `<b>${label}</b> caught <b>${pct(m.detection_probability)}</b> of DME samples (<b>${pct(m.false_alarm_rate, 2)}</b> false alarms). From the unblanked signal, the receiver locked onto <b>PRN ${det.prn_id}</b> at <b>${det.doppler_hz >= 0 ? "+" : ""}${det.doppler_hz.toFixed(0)} Hz</b>, reconstructed the missing NavIC chips inside the gaps (<b>${pct(m.gap_waveform_match)}</b> match), and achieved <b>${m.post_corr_snr_db.toFixed(2)} dB</b> post-correlation SNR (<b>${signedDb(m.snr_recovery_db)}</b> gain).`;
}

function activeDataSlice() {
  if (zoomMode === "pulse" && result.pulse_zoom && result.pulse_zoom.index.length > 0) {
    return result.pulse_zoom;
  }
  return result.samples;
}

const seriesSpecs = {
  signal: [
    ["Received (NavIC + noise + DME)", "#287d8b", "input", 1.25],
    ["Clean reference", "#7b8a80", "clean", 1.2],
  ],
  decision: [
    ["Detector score", "#bd7e2e", "score", 1.9],
    ["DME truth", "#cf6c5c", "truth", 1.4],
    ["Blanking decision", "#298f72", "mask", 1.6],
  ],
  blanking: [
    ["Before (raw with DME)", "#c4cbc6", "input", 1.1],
    ["Clean NavIC reference", "#5e6d64", "clean", 1.2],
    ["In-place recovered NavIC", "#298f72", "reconstructed", 1.85],
  ],
};

function renderRecoveryExtras() {
  const show = activeView === "recovery" && result && result.recovery;
  $("recovery-extras").hidden = !show;
  $("zoom-switch").style.display = activeView === "recovery" ? "none" : "flex";
  if (!show) return;

  const rec = result.recovery;
  const maxPrnScore = Math.max(...rec.prn_scan.map((r) => r.score), 1);
  const winnerId = rec.detected.prn_id;
  $("prn-bars").innerHTML = rec.prn_scan.map(({ prn_id, score }) => {
    const widthPct = Math.min(100, (score / maxPrnScore) * 100);
    const isWin = prn_id === winnerId;
    return `
      <div class="prn-row ${isWin ? "winner" : ""}">
        <span class="prn-name">PRN ${prn_id}</span>
        <div class="prn-track"><div class="prn-fill" style="width:${widthPct.toFixed(1)}%"></div></div>
        <span class="prn-score">${score.toFixed(1)}×</span>
      </div>
    `;
  }).join("");

  const canvas = $("doppler-chart");
  const rect = canvas.getBoundingClientRect();
  if (!rect.width) return;
  const scale = Math.min(window.devicePixelRatio || 1, 2);
  const w = rect.width;
  const h = rect.height || 130;
  canvas.width = Math.round(w * scale);
  canvas.height = Math.round(h * scale);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const freqs = rec.doppler_scan.frequencies_hz;
  const scores = rec.doppler_scan.scores;
  const pad = { l: 34, r: 10, t: 10, b: 22 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  const maxS = Math.max(...scores, 4) * 1.1;
  const px = (i) => pad.l + (i / Math.max(freqs.length - 1, 1)) * pw;
  const py = (v) => pad.t + (1 - v / maxS) * ph;

  ctx.strokeStyle = "#e8e9e3";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.l, py(1));
  ctx.lineTo(w - pad.r, py(1));
  ctx.stroke();

  ctx.strokeStyle = "#298f72";
  ctx.lineWidth = 2;
  ctx.beginPath();
  scores.forEach((v, i) => {
    if (i === 0) ctx.moveTo(px(i), py(v));
    else ctx.lineTo(px(i), py(v));
  });
  ctx.stroke();

  ctx.fillStyle = "#79817b";
  ctx.font = "10px DM Mono, monospace";
  ctx.textAlign = "left";
  ctx.fillText(`${(freqs[0] / 1000).toFixed(0)} kHz`, pad.l, h - 6);
  ctx.textAlign = "center";
  ctx.fillText(`${((freqs[0] + freqs.at(-1)) / 2000).toFixed(1)} kHz`, pad.l + pw / 2, h - 6);
  ctx.textAlign = "right";
  ctx.fillText(`+${(freqs.at(-1) / 1000).toFixed(0)} kHz`, w - pad.r, h - 6);
  $("doppler-peak-label").textContent = `Locked: ${rec.detected.doppler_hz >= 0 ? "+" : ""}${rec.detected.doppler_hz.toFixed(0)} Hz`;
}

function drawRecoveryChart(ctx, width, height, pad, plotW, plotH) {
  const rec = result.recovery;
  const lags = rec.lags_chips;
  const recSeries = [
    ["Unmitigated DME", "#cf6c5c", rec.unmitigated_corr, 1.5],
    ["Recovered after blanking", "#298f72", rec.blanked_corr, 2.3],
    ["Oracle truth blanking", "#93a097", rec.oracle_corr, 1.3],
  ];
  const maxVal = Math.max(6, ...rec.unmitigated_corr, ...rec.blanked_corr, ...rec.oracle_corr) * 1.1;
  const min = 0;
  const px = (i) => pad.l + (i / Math.max(lags.length - 1, 1)) * plotW;
  const py = (v) => pad.t + (1 - (v - min) / (maxVal - min)) * plotH;

  ctx.strokeStyle = "#e8e9e3"; ctx.lineWidth = 1; ctx.fillStyle = "#79817b";
  ctx.font = "11px Inter, system-ui, sans-serif";
  for (let tick = 0; tick <= 4; tick++) {
    const y = pad.t + tick * plotH / 4;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(width - pad.r, y); ctx.stroke();
    const value = maxVal - (tick / 4) * (maxVal - min);
    ctx.fillText(`${value.toFixed(1)}×`, 5, y + 4);
  }

  // Noise floor (1x RMS) reference line
  ctx.save();
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = "#bd7e2e";
  ctx.beginPath();
  ctx.moveTo(pad.l, py(1.0));
  ctx.lineTo(width - pad.r, py(1.0));
  ctx.stroke();
  ctx.restore();
  ctx.fillStyle = "#bd7e2e";
  ctx.fillText("1× noise floor", pad.l + 6, py(1.0) - 5);

  ctx.fillStyle = "#79817b";
  ctx.textAlign = "left"; ctx.fillText(`${lags[0].toFixed(0)} chips`, pad.l, height - 12);
  ctx.textAlign = "center"; ctx.fillText("0 (true satellite delay)", pad.l + plotW / 2, height - 12);
  ctx.textAlign = "right"; ctx.fillText(`+${lags.at(-1).toFixed(0)} chips`, width - pad.r, height - 12);
  ctx.textAlign = "left";

  recSeries.forEach(([, color, values, lineWidth]) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.beginPath();
    values.forEach((v, i) => {
      if (i === 0) ctx.moveTo(px(i), py(v)); else ctx.lineTo(px(i), py(v));
    });
    ctx.stroke();
  });

  lastChartMeta = {
    mode: "recovery",
    pad, plotW, plotH, width, height,
    count: lags.length,
    xValues: lags,
    xUnit: "chips",
    lines: recSeries.map(([name, color, values]) => ({ name, color, values })),
  };

  $("chart-legend").innerHTML = `${recSeries.map(([name, color]) => `<span><i style="--swatch:${color}"></i>${name}</span>`).join("")}<span><i style="--swatch:#bd7e2e"></i>Noise floor (1× RMS)</span>`;
  $("chart-empty").hidden = true;
  $("chart-caption").textContent = `PRN correlation peak (height = signal strength relative to the 1× noise floor): the green curve spikes sharply at lag 0 (true delay) after blanking, restoring +${result.metrics.snr_recovery_db.toFixed(2)} dB over the DME-corrupted red curve and matching the gray ideal-blanking ceiling.`;
}

function drawChart() {
  if (!result) return;
  renderRecoveryExtras();

  const canvas = $("main-chart");
  const rect = canvas.getBoundingClientRect();
  if (!rect.width) return;
  const scale = Math.min(window.devicePixelRatio || 1, 2);
  const width = rect.width;
  const height = rect.height || 340;
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const pad = { l: 54, r: 18, t: 20, b: 40 };
  const plotW = width - pad.l - pad.r;
  const plotH = height - pad.t - pad.b;

  if (activeView === "recovery") {
    drawRecoveryChart(ctx, width, height, pad, plotW, plotH);
    drawHoverOverlay(ctx);
    return;
  }

  const samples = activeDataSlice();
  const specs = seriesSpecs[activeView];
  const maxAmp = Math.max(...samples.input.map(Math.abs), ...samples.clean.map(Math.abs), 0.0001);
  const maxScore = Math.max(...samples.score.map(Math.abs), result.threshold || 0, 0.0001);
  let min = activeView === "decision" ? 0 : -maxAmp * 1.15;
  let max = activeView === "decision" ? Math.max(maxScore * 1.12, 1) : maxAmp * 1.15;
  const px = (i) => pad.l + (i / Math.max(samples.index.length - 1, 1)) * plotW;
  const py = (v) => pad.t + (1 - (v - min) / (max - min)) * plotH;

  // Highlight DME truth zones
  ctx.fillStyle = "rgba(207,108,92,.13)";
  const barW = Math.max(1.5, plotW / samples.index.length + 0.6);
  samples.truth.forEach((v, i) => {
    if (v) ctx.fillRect(px(i), pad.t, barW, plotH);
  });

  // On blanking view, also show blanked mask zones lightly in green
  if (activeView === "blanking") {
    ctx.fillStyle = "rgba(41,143,114,.10)";
    samples.mask.forEach((v, i) => {
      if (v) ctx.fillRect(px(i), pad.t, barW, plotH);
    });
  }

  ctx.strokeStyle = "#e8e9e3"; ctx.lineWidth = 1; ctx.fillStyle = "#79817b";
  ctx.font = "11px Inter, system-ui, sans-serif";
  for (let tick = 0; tick <= 4; tick++) {
    const y = pad.t + tick * plotH / 4;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(width - pad.r, y); ctx.stroke();
    const value = max - (tick / 4) * (max - min);
    ctx.fillText(activeView === "decision" ? value.toFixed(2) : value.toFixed(1), 5, y + 4);
  }

  const startMs = (samples.index[0] / result.sample_rate) * 1000;
  const endMs = (samples.index.at(-1) / result.sample_rate) * 1000;
  ctx.fillStyle = "#79817b";
  ctx.textAlign = "left";
  ctx.fillText(`sample ${samples.index[0]} (${startMs.toFixed(3)} ms)`, pad.l, height - 12);
  ctx.textAlign = "right";
  ctx.fillText(`sample ${samples.index.at(-1)} (${endMs.toFixed(3)} ms)`, width - pad.r, height - 12);
  ctx.textAlign = "left";

  // Draw threshold line on Decision view
  if (activeView === "decision" && typeof result.threshold === "number") {
    const ty = py(Math.min(result.threshold, max));
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = "#202a26";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(pad.l, ty);
    ctx.lineTo(width - pad.r, ty);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = "#202a26";
    ctx.fillText(`Threshold (${result.threshold.toFixed(2)})`, pad.l + 6, Math.max(pad.t + 12, ty - 5));
  }

  const lines = [];
  specs.forEach(([name, color, key, lineWidth]) => {
    const values = samples[key];
    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.globalAlpha = key === "input" && activeView === "blanking" ? 0.6 : 1;
    ctx.beginPath();
    const mapped = values.map((raw, i) => {
      const value = key === "truth" || key === "mask" ? raw * max * 0.88 : key === "score" ? Math.min(raw, max) : raw;
      if (i === 0) ctx.moveTo(px(i), py(value)); else ctx.lineTo(px(i), py(value));
      return raw;
    });
    ctx.stroke();
    ctx.globalAlpha = 1;
    lines.push({ name, color, values: mapped });
  });

  lastChartMeta = {
    mode: "samples",
    pad, plotW, plotH, width, height,
    count: samples.index.length,
    xValues: samples.index,
    xUnit: "sample",
    lines,
  };

  const extraLegend = activeView === "decision" ? `<span><i style="--swatch:#202a26"></i>Threshold</span>` : `<span><i style="--swatch:#cf6c5c"></i>Injected DME pulse zone</span>`;
  $("chart-legend").innerHTML = `${specs.map(([name, color]) => `<span><i style="--swatch:${color}"></i>${name}</span>`).join("")}${extraLegend}`;
  $("chart-empty").hidden = true;

  const captions = {
    signal: zoomMode === "pulse"
      ? "Zoomed on the first DME pulse pair (coral bands): notice the two smooth flat-topped pulses 12 μs (49 samples) apart towering over the NavIC + noise floor."
      : "Coral bands show where twin DME pulses hit the signal. Click “Zoom to DME pulse” above to inspect the pulse shape up close.",
    decision: zoomMode === "pulse"
      ? "Zoomed detector decision: when the amber wavelet evidence crosses the dashed threshold, the green blanking mask turns ON across both pulses."
      : "Compare the amber detector evidence against the dashed threshold. Overlap between green mask and coral truth is true detection; green outside coral is a false alarm.",
    blanking: zoomMode === "pulse"
      ? "Zoomed in-place recovery: instead of leaving flat zeros inside the coral DME pulse band, the green line restores the recovered NavIC BPSK chips matching the dark gray clean reference!"
      : "DME spikes (faded gray) are replaced in-place by the recovered NavIC chips (green) inside flagged regions instead of leaving zeros. Zoom to DME pulse to see the restored chips.",
  };
  $("chart-caption").textContent = captions[activeView];
  drawHoverOverlay(ctx);
}

function drawHoverOverlay(ctx) {
  if (hoverIndex === null || !lastChartMeta || hoverIndex < 0 || hoverIndex >= lastChartMeta.count) {
    $("chart-tooltip").hidden = true;
    return;
  }
  const { pad, plotW, plotH, count, xValues, xUnit, lines } = lastChartMeta;
  const x = pad.l + (hoverIndex / Math.max(count - 1, 1)) * plotW;
  ctx.save();
  ctx.strokeStyle = "rgba(32,42,38,0.35)";
  ctx.lineWidth = 1;
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(x, pad.t);
  ctx.lineTo(x, pad.t + plotH);
  ctx.stroke();
  ctx.restore();

  const xLabel = xUnit === "chips" ? `Lag ${xValues[hoverIndex].toFixed(2)} ch` : `Sample #${xValues[hoverIndex]}`;
  const rows = lines.map((l) => `<div style="color:${l.color}">${l.name}: <b>${l.values[hoverIndex].toFixed(2)}</b></div>`).join("");
  const tt = $("chart-tooltip");
  tt.innerHTML = `<div class="tt-head">${xLabel}</div>${rows}`;
  tt.hidden = false;
  const left = x > lastChartMeta.width * 0.65 ? x - 195 : x + 12;
  tt.style.left = `${Math.max(8, left)}px`;
  tt.style.top = `${pad.t + 8}px`;
}

async function run() {
  $("status").innerHTML = "<i></i>Running simulation…";
  $("run").disabled = true;
  $("randomize").disabled = true;
  try {
    const response = await fetch(`${API}/simulate?${query()}`);
    if (!response.ok) throw new Error(`API returned ${response.status}`);
    result = await response.json();
    renderMetrics(result.metrics, result.recovery);
    renderBlindProof(result.recovery);
    renderSummary(result.metrics, result.detector, result.recovery);
    drawChart();
    $("mse-label").textContent = `${result.samples.index.length.toLocaleString()} plotted pts · PRN ${result.recovery.detected.prn_id} locked`;
    $("status").innerHTML = "<i></i>Simulator ready";
  } catch (error) {
    $("status").innerHTML = "<i class='error-dot'></i>Simulator unavailable";
    $("trial-badge").textContent = "Start the local API to run a trial";
    $("trial-summary").textContent = `Could not reach the simulator (${error.message}). Start it with “python -m uvicorn api:app --host 127.0.0.1 --port 8000”.`;
    $("chart-empty").hidden = false;
    $("chart-empty").textContent = "No trial loaded. Start the simulator API, then run again.";
  } finally {
    $("run").disabled = false;
    $("randomize").disabled = false;
  }
}

controls.forEach(([id]) => $(id).addEventListener("input", syncLabels));
$("run").addEventListener("click", run);
$("randomize").addEventListener("click", () => {
  currentSeed = Math.floor(1000000 + Math.random() * 89999999);
  syncLabels();
  run();
});
$("detector").addEventListener("change", run);
$("samples").addEventListener("change", run);
$("events").addEventListener("change", run);

document.querySelectorAll(".view-button").forEach((button) => button.addEventListener("click", () => {
  activeView = button.dataset.view;
  hoverIndex = null;
  document.querySelectorAll(".view-button").forEach((item) => {
    const active = item === button;
    item.classList.toggle("active", active);
    item.setAttribute("aria-selected", String(active));
  });
  if (result) renderSummary(result.metrics, result.detector, result.recovery);
  drawChart();
}));

document.querySelectorAll(".zoom-button").forEach((button) => button.addEventListener("click", () => {
  zoomMode = button.dataset.zoom;
  hoverIndex = null;
  document.querySelectorAll(".zoom-button").forEach((item) => item.classList.toggle("active", item === button));
  if (result) renderSummary(result.metrics, result.detector, result.recovery);
  drawChart();
}));

$("main-chart").addEventListener("mousemove", (e) => {
  if (!lastChartMeta) return;
  const rect = $("main-chart").getBoundingClientRect();
  const x = e.clientX - rect.left;
  const { pad, plotW, count } = lastChartMeta;
  if (x < pad.l || x > pad.l + plotW) {
    hoverIndex = null;
  } else {
    hoverIndex = Math.round(((x - pad.l) / plotW) * (count - 1));
  }
  drawChart();
});
$("main-chart").addEventListener("mouseleave", () => {
  hoverIndex = null;
  drawChart();
});

resizeObserver = new ResizeObserver(drawChart);
resizeObserver.observe($("main-chart"));
syncLabels();
run();
