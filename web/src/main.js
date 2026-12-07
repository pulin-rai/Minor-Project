import "./style.css";

const API = "http://localhost:8000";
const $ = (id) => document.getElementById(id);
let result = null;
let activeView = "signal";
let resizeObserver;

const controls = [
  ["snr", "snr_db", (v) => `${v} dB`],
  ["dme-snr", "dme_snr_db", (v) => `${v} dB`],
];

function syncLabels() {
  controls.forEach(([id, , format]) => { $(`${id}-value`).textContent = format($(id).value); });
}

function query() {
  const params = new URLSearchParams({ detector: $("detector").value, samples: $("samples").value, seed: "20260930" });
  controls.forEach(([id, key]) => params.set(key, $(id).value));
  params.set("dme_width", "14");
  params.set("dme_spacing", "49");
  if ($("events").value !== "random") params.set("dme_events", $("events").value);
  return params;
}

const pct = (n, digits = 1) => `${(n * 100).toFixed(digits)}%`;
const signedDb = (n) => `${n >= 0 ? "+" : ""}${n.toFixed(2)} dB`;

function renderMetrics(m) {
  const data = [
    ["Samples detected", pct(m.detection_probability), "Of all contaminated samples", "good"],
    ["Clean samples flagged", pct(m.false_alarm_rate, 2), "False alarm rate", "watch"],
    ["Pulse pairs found", pct(m.event_detection_rate), "Complete injected events", "good"],
    ["Interference remaining", pct(m.residual_interference_power_ratio), "After zeroing flagged samples", "watch"],
    ["Post-corr SNR", `${m.post_corr_snr_db.toFixed(2)} dB`, "After PRN despreading", "good"],
    ["SNR recovered", signedDb(m.snr_recovery_db), "Gain vs. unmitigated DME", "good"],
    ["Effective C/N₀", `${m.effective_cn0_dbhz.toFixed(1)} dB-Hz`, "Recovered carrier-to-noise", "good"],
    ["Code lock", m.acquisition_success ? `Locked (${m.code_phase_error_chips.toFixed(2)} ch)` : "Unlocked", "Prompt phase error", m.acquisition_success ? "good" : "watch"],
  ];
  $("metrics").innerHTML = data.map(([label, value, hint, type]) => `<article class="metric"><span class="metric-label">${label}<i class="metric-info" title="${hint}">i</i></span><strong class="${type}">${value}</strong><small>${hint}</small></article>`).join("");
}

function renderSummary(m, detector) {
  const names = { learned: "Learned wavelet", db2: "db2 wavelet", db4: "db4 wavelet", amplitude: "Amplitude threshold" };
  const label = names[detector] || detector;
  $("trial-badge").textContent = `${label} · same trial across views`;
  $("trial-summary").innerHTML = `<b>${label}</b> detected <b>${pct(m.detection_probability)}</b> of DME samples (<b>${pct(m.false_alarm_rate, 2)}</b> false alarms) and recovered NavIC PRN correlation to <b>${m.post_corr_snr_db.toFixed(2)} dB</b> (<b>${signedDb(m.snr_recovery_db)}</b> vs. unmitigated, <b>C/N₀ = ${m.effective_cn0_dbhz.toFixed(1)} dB-Hz</b>).`;
}

const series = {
  signal: [
    ["Received signal", "#287d8b", "input"], ["Clean reference", "#99a59c", "clean"],
  ],
  decision: [["Detector evidence", "#bd7e2e", "score"], ["Injected interference", "#cf6c5c", "truth"], ["Detector mask", "#298f72", "mask"]],
  blanking: [["Received signal", "#aeb9b2", "input"], ["After blanking", "#298f72", "blanked"], ["Injected interference", "#cf6c5c", "truth"]],
};

function drawRecoveryChart(ctx, width, height, pad, plotW, plotH) {
  const rec = result.recovery;
  const lags = rec.lags_chips;
  const recSeries = [
    ["Unmitigated DME", "#cf6c5c", rec.unmitigated_corr, 1.5],
    ["Recovered after blanking", "#298f72", rec.blanked_corr, 2.2],
    ["Oracle truth blanking", "#9aa59c", rec.oracle_corr, 1.3],
  ];
  const maxVal = Math.max(
    1.05,
    ...rec.unmitigated_corr,
    ...rec.blanked_corr,
    ...rec.oracle_corr,
  );
  const min = 0;
  const max = maxVal * 1.08;
  const px = (i) => pad.l + (i / Math.max(lags.length - 1, 1)) * plotW;
  const py = (v) => pad.t + (1 - (v - min) / (max - min)) * plotH;

  ctx.strokeStyle = "#e8e9e3"; ctx.lineWidth = 1; ctx.fillStyle = "#79817b";
  ctx.font = "11px Inter, system-ui, sans-serif";
  for (let tick = 0; tick <= 4; tick++) {
    const y = pad.t + tick * plotH / 4;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(width - pad.r, y); ctx.stroke();
    const value = max - (tick / 4) * (max - min);
    ctx.fillText(value.toFixed(2), 5, y + 4);
  }
  ctx.fillStyle = "#79817b";
  ctx.textAlign = "left"; ctx.fillText(`${lags[0].toFixed(0)} chips`, pad.l, height - 12);
  ctx.textAlign = "center"; ctx.fillText("0 (true code phase)", pad.l + plotW / 2, height - 12);
  ctx.textAlign = "right"; ctx.fillText(`+${lags.at(-1).toFixed(0)} chips`, width - pad.r, height - 12);
  ctx.textAlign = "left";

  recSeries.forEach(([name, color, values, lineWidth]) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.beginPath();
    values.forEach((v, i) => {
      if (i === 0) ctx.moveTo(px(i), py(v)); else ctx.lineTo(px(i), py(v));
    });
    ctx.stroke();
  });

  $("chart-legend").innerHTML = recSeries.map(([name, color]) => `<span><i style="--swatch:${color}"></i>${name}</span>`).join("");
  $("chart-empty").hidden = true;
  $("chart-caption").textContent = `PRN correlation around true code phase: blanking suppresses DME sidelobes and restores the NavIC correlation peak (${signedDb(result.metrics.snr_recovery_db)} post-correlation SNR gain, peak-to-sidelobe ${result.metrics.peak_to_next_ratio.toFixed(2)} vs. ${rec.unmitigated.peak_to_next_ratio.toFixed(2)} unmitigated).`;
}

function drawChart() {
  if (!result) return;
  const canvas = $("main-chart");
  const rect = canvas.getBoundingClientRect();
  if (!rect.width) return;
  const scale = Math.min(window.devicePixelRatio || 1, 2);
  const width = rect.width;
  const height = rect.height || 330;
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
    return;
  }

  const samples = result.samples;
  const specs = series[activeView];
  const maxAmp = Math.max(...samples.input.map(Math.abs), ...samples.clean.map(Math.abs), 0.0001);
  const maxScore = Math.max(...samples.score.map(Math.abs), 0.0001);
  let min = activeView === "decision" ? 0 : -maxAmp * 1.15;
  let max = activeView === "decision" ? Math.max(maxScore * 1.12, 1) : maxAmp * 1.15;
  const px = (i) => pad.l + (i / Math.max(samples.index.length - 1, 1)) * plotW;
  const py = (v) => pad.t + (1 - (v - min) / (max - min)) * plotH;

  if (activeView !== "decision") {
    ctx.fillStyle = "rgba(207,108,92,.11)";
    samples.truth.forEach((v, i) => { if (v) ctx.fillRect(px(i), pad.t, Math.max(1, plotW / samples.index.length + 0.5), plotH); });
  }
  ctx.strokeStyle = "#e8e9e3"; ctx.lineWidth = 1; ctx.fillStyle = "#79817b";
  ctx.font = "11px Inter, system-ui, sans-serif";
  for (let tick = 0; tick <= 4; tick++) {
    const y = pad.t + tick * plotH / 4;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(width - pad.r, y); ctx.stroke();
    const value = max - (tick / 4) * (max - min);
    ctx.fillText(activeView === "decision" ? value.toFixed(1) : value.toFixed(2), 5, y + 4);
  }
  ctx.fillStyle = "#79817b"; ctx.textAlign = "left"; ctx.fillText("0", pad.l, height - 12);
  ctx.textAlign = "right"; ctx.fillText(`${samples.index.at(-1)} samples`, width - pad.r, height - 12); ctx.textAlign = "left";
  specs.forEach(([name, color, key]) => {
    const values = samples[key];
    ctx.strokeStyle = color; ctx.lineWidth = key === "input" ? 1.2 : 1.7;
    ctx.globalAlpha = key === "input" ? 0.78 : 1;
    ctx.beginPath();
    values.forEach((raw, i) => {
      const value = key === "truth" || key === "mask" ? raw * max * 0.88 : key === "score" ? Math.min(raw, max) : raw;
      if (i === 0) ctx.moveTo(px(i), py(value)); else ctx.lineTo(px(i), py(value));
    });
    ctx.stroke(); ctx.globalAlpha = 1;
  });
  $("chart-legend").innerHTML = specs.map(([name, color]) => `<span><i style="--swatch:${color}"></i>${name}</span>`).join("");
  $("chart-empty").hidden = true;
  const captions = {
    signal: "Coral bands show where interference was injected. The received signal contains both background noise and DME pulses; the clean reference shows the underlying simulated signal.",
    decision: "Compare the detector evidence with the injected regions. The mask is the actual blanking decision: overlap with truth is detected interference; mask outside truth is a false alarm.",
    blanking: "The detector mask is applied by setting flagged samples to zero. Switch to NavIC recovery to see the PRN correlation peak extracted from this blanked IF stream.",
  };
  $("chart-caption").textContent = captions[activeView];
}

async function run() {
  $("status").innerHTML = "<i></i>Running simulation…";
  $("run").disabled = true;
  try {
    const response = await fetch(`${API}/simulate?${query()}`);
    if (!response.ok) throw new Error(`API returned ${response.status}`);
    result = await response.json();
    renderMetrics(result.metrics);
    renderSummary(result.metrics, result.detector);
    drawChart();
    $("mse-label").textContent = `${result.samples.index.length.toLocaleString()} plotted samples · ${Number($("samples").value).toLocaleString()} total`;
    $("status").innerHTML = "<i></i>Simulator ready";
  } catch (error) {
    $("status").innerHTML = "<i class='error-dot'></i>Simulator unavailable";
    $("trial-badge").textContent = "Start the local API to run a trial";
    $("trial-summary").textContent = `Could not reach the simulator (${error.message}). Start it with “python -m uvicorn api:app --host 127.0.0.1 --port 8000” from the project folder.`;
    $("chart-empty").hidden = false;
    $("chart-empty").textContent = "No trial loaded. Start the simulator API, then run again.";
  } finally { $("run").disabled = false; }
}

controls.forEach(([id]) => $(id).addEventListener("input", syncLabels));
$("run").addEventListener("click", run);
document.querySelectorAll(".view-button").forEach((button) => button.addEventListener("click", () => {
  activeView = button.dataset.view;
  document.querySelectorAll(".view-button").forEach((item) => { const active = item === button; item.classList.toggle("active", active); item.setAttribute("aria-selected", String(active)); });
  drawChart();
}));
resizeObserver = new ResizeObserver(drawChart);
resizeObserver.observe($("main-chart"));
syncLabels();
run();
