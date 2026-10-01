import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const API = "http://localhost:8000";
const element = (id) => document.getElementById(id);
const params = ["samples", "if-frequency", "snr", "dme-snr", "width", "spacing", "events", "wavelet", "level", "threshold", "guard", "mitigation"];
let sceneState;

const formatters = {
  "if-frequency": (value) => `${value} kHz`, snr: (value) => `${value} dB`, "dme-snr": (value) => `${value} dB`,
  width: (value) => `${value} samples`, spacing: (value) => `${value} samples`, events: (value) => value,
  level: (value) => value, threshold: (value) => value, guard: (value) => value,
};

function syncLabels() {
  Object.entries(formatters).forEach(([id, format]) => {
    const output = element(`${id}-value`);
    if (output) output.textContent = format(element(id).value);
  });
}

function queryString() {
  const query = new URLSearchParams();
  params.forEach((id) => {
    const key = { "if-frequency": "if_frequency_khz", snr: "snr_db", "dme-snr": "dme_snr_db", width: "dme_width", spacing: "dme_spacing", events: "dme_events", threshold: "threshold_scale" }[id] || id;
    query.set(key, element(id).value);
  });
  query.set("seed", "20260930");
  return query;
}

function renderMetrics(metrics) {
  const values = [
    ["Detection", `${(metrics.detection_probability * 100).toFixed(1)}%`], ["False alarm", `${(metrics.false_alarm_rate * 100).toFixed(1)}%`],
    ["Blanking region", `${(metrics.blanking_ratio * 100).toFixed(1)}%`], ["Preservation", `${(metrics.signal_preservation_ratio * 100).toFixed(1)}%`],
    ["Recovery MSE", metrics.recovery_mse.toFixed(3)], ["Acquisition", metrics.acquisition_success ? "PASS" : "FAIL"],
  ];
  element("metrics").innerHTML = values.map(([label, value]) => `<div class="metric"><span>${label}</span><strong>${value}</strong></div>`).join("");
}

function line(points, color, width = 1.5) {
  const geometry = new THREE.BufferGeometry().setFromPoints(points);
  return new THREE.Line(geometry, new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.9, linewidth: width }));
}

function buildScene(data) {
  const host = element("scene");
  host.innerHTML = "";
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(host.clientWidth, 520);
  host.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x101719);
  const camera = new THREE.PerspectiveCamera(38, host.clientWidth / 520, 0.1, 1000);
  camera.position.set(0, 3.1, 8.8);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.target.set(0, 0.25, 0);
  const root = new THREE.Group();
  const input = data.samples.input;
  const output = data.samples.output;
  const truth = data.samples.truth;
  const error = data.samples.error;
  const xScale = 7 / Math.max(1, input.length - 1);
  const amplitudes = [...input, ...output];
  const amplitudeScale = 2.2 / Math.max(1, Math.max(...amplitudes.map((value) => Math.abs(value))));
  const makePoints = (values, z) => values.map((value, index) => new THREE.Vector3(index * xScale - 3.5, value * amplitudeScale, z));
  root.add(line(makePoints(input, 0), 0x4ca6c8));
  root.add(line(makePoints(output, 0.85), 0x3fd4a5, 2));
  const errorPoints = [];
  error.forEach((value, index) => { if (truth[index] || Math.abs(value) > 1.4) errorPoints.push(new THREE.Vector3(index * xScale - 3.5, value * amplitudeScale, 1.7)); });
  if (errorPoints.length > 1) root.add(line(errorPoints, 0xf0a35b, 2));
  const grid = new THREE.GridHelper(7, 14, 0x345056, 0x203337);
  grid.rotation.x = Math.PI / 2;
  grid.position.set(0, 0, 0.4);
  root.add(grid);
  const axis = line([new THREE.Vector3(-3.5, -2.2, 0), new THREE.Vector3(3.5, -2.2, 0)], 0x8aa0a3);
  root.add(axis);
  truth.forEach((active, index) => {
    if (!active) return;
    const height = 4.3;
    const pulse = line([new THREE.Vector3(index * xScale - 3.5, -2.1, 1.25), new THREE.Vector3(index * xScale - 3.5, height - 2.1, 1.25)], 0xe46d78);
    root.add(pulse);
  });
  scene.add(root);
  const animate = () => { controls.update(); renderer.render(scene, camera); requestAnimationFrame(animate); };
  animate();
  sceneState = { renderer, camera, controls };
}

function drawChart(canvas, series, colors, labels, yLabel) {
  const context = canvas.getContext("2d");
  const width = canvas.clientWidth * window.devicePixelRatio;
  const height = 300 * window.devicePixelRatio;
  canvas.width = width; canvas.height = height;
  context.clearRect(0, 0, width, height);
  const all = series.flat();
  const max = Math.max(...all.map((value) => Math.abs(value)), 1e-9);
  const pad = 32 * window.devicePixelRatio;
  const plotWidth = width - pad * 1.5;
  const plotHeight = height - pad * 1.5;
  context.strokeStyle = "#314448"; context.lineWidth = 1;
  context.beginPath(); context.moveTo(pad, height - pad); context.lineTo(width - pad / 2, height - pad); context.stroke();
  series.forEach((values, seriesIndex) => {
    context.strokeStyle = colors[seriesIndex]; context.lineWidth = 1.5 * window.devicePixelRatio; context.beginPath();
    values.forEach((value, index) => {
      const x = pad + (index / Math.max(1, values.length - 1)) * plotWidth;
      const y = height / 2 - (value / max) * (plotHeight / 2);
      if (index === 0) context.moveTo(x, y); else context.lineTo(x, y);
    });
    context.stroke();
  });
  context.font = `${11 * window.devicePixelRatio}px sans-serif`; labels.forEach((label, index) => { context.fillStyle = colors[index]; context.fillText(label, pad + index * 120 * window.devicePixelRatio, 16 * window.devicePixelRatio); });
  context.fillStyle = "#778d90"; context.fillText(yLabel, 6, height / 2);
}

async function run() {
  element("status").textContent = "Running matched trial...";
  element("run").disabled = true;
  try {
    const response = await fetch(`${API}/simulate?${queryString()}`);
    if (!response.ok) throw new Error(`API ${response.status}`);
    const data = await response.json();
    renderMetrics(data.metrics);
    buildScene(data);
    element("score-label").textContent = data.score_label;
    element("mse-label").textContent = `blank ${data.metrics.blank_mse.toFixed(3)} · recovery ${data.metrics.recovery_mse.toFixed(3)} · soft ${data.metrics.soft_mse.toFixed(3)} · shrink ${data.metrics.shrink_mse.toFixed(3)}`;
    drawChart(element("evidence"), [data.samples.input, data.samples.score, data.samples.truth, data.samples.mask], ["#4ca6c8", "#00c6b3", "#e46d78", "#f0a35b"], ["input", "score", "DME", "mask"], "evidence");
    drawChart(element("comparison"), [data.samples.input, data.samples.output, data.samples.clean], ["#4ca6c8", "#3fd4a5", "#dce7df"], ["input", "output", "clean model"], "amplitude");
    element("status").textContent = "Simulation synchronized";
  } catch (error) { element("status").textContent = `API unavailable: ${error.message}`; }
  element("run").disabled = false;
}

params.forEach((id) => { const control = element(id); if (control) control.addEventListener("input", syncLabels); });
element("run").addEventListener("click", run);
syncLabels();
run();