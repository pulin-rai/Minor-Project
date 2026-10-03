import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import "./style.css";

const API = "http://localhost:8000";
const $ = (id) => document.getElementById(id);
let sceneState;

const controls = [
  ["snr", "snr_db", (value) => `${value} dB`],
  ["dme-snr", "dme_snr_db", (value) => `${value} dB`],
  ["width", "dme_width", (value) => `${value} samples`],
  ["spacing", "dme_spacing", (value) => `${value} samples`],
  ["events", "dme_events", (value) => value],
];

function syncLabels() {
  controls.forEach(([id, , format]) => { $(`${id}-value`).textContent = format($(id).value); });
}

function query() {
  const params = new URLSearchParams();
  params.set("detector", $("detector").value);
  params.set("samples", $("samples").value);
  controls.forEach(([id, key]) => params.set(key, $(id).value));
  params.set("seed", "20260930");
  return params;
}

function renderMetrics(metrics) {
  const values = [
    ["Detection", `${(metrics.detection_probability * 100).toFixed(1)}%`, "contaminated samples found"],
    ["False alarm", `${(metrics.false_alarm_rate * 100).toFixed(2)}%`, "clean samples marked"],
    ["Marked samples", `${(metrics.marked_ratio * 100).toFixed(1)}%`, "of the whole signal"],
    ["Event detection", `${(metrics.event_detection_rate * 100).toFixed(1)}%`, "complete pulse pairs found"],
    ["False events", metrics.false_event_count.toFixed(1), "extra detected regions"],
  ];
  $("metrics").innerHTML = values.map(([label, value, hint]) => `<div class="metric"><span>${label}</span><strong>${value}</strong><small>${hint}</small></div>`).join("");
}

function renderSummary(metrics, detector) {
  const detection = (metrics.detection_probability * 100).toFixed(1);
  const falseAlarm = (metrics.false_alarm_rate * 100).toFixed(2);
  const events = (metrics.event_detection_rate * 100).toFixed(1);
  $("trial-summary").innerHTML = `<b>${detector}</b> found <b>${detection}%</b> of contaminated samples and <b>${events}%</b> of complete DME pairs. It marked <b>${falseAlarm}%</b> of clean samples by mistake. Compare the coral truth lines with the mint mask lines in the 3D scene: overlap is a hit; mint without coral is a false alarm.`;
}

function line(points, color, opacity = 0.9, width = 1.5) {
  const geometry = new THREE.BufferGeometry().setFromPoints(points);
  return new THREE.Line(geometry, new THREE.LineBasicMaterial({ color, transparent: true, opacity, linewidth: width }));
}

function buildScene(data) {
  const host = $("scene");
  host.innerHTML = "";
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(host.clientWidth, 530);
  host.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x111a1c);
  const camera = new THREE.PerspectiveCamera(38, host.clientWidth / 530, 0.1, 1000);
  camera.position.set(0, 3.4, 9.2);
  const orbit = new OrbitControls(camera, renderer.domElement);
  orbit.enableDamping = true;
  orbit.target.set(0, 0, 0.2);
  const root = new THREE.Group();
  const input = data.samples.input;
  const clean = data.samples.clean;
  const score = data.samples.score;
  const truth = data.samples.truth;
  const mask = data.samples.mask;
  const xScale = 7 / Math.max(input.length - 1, 1);
  const allValues = [...input, ...clean];
  const amplitudeScale = 2.15 / Math.max(Math.max(...allValues.map((value) => Math.abs(value))), 1e-6);
  const scoreScale = 1.8 / Math.max(Math.max(...score.map((value) => Math.abs(value))), 1e-6);
  const points = (values, z, scale = amplitudeScale) => values.map((value, index) => new THREE.Vector3(index * xScale - 3.5, value * scale, z));
  root.add(line(points(input, 0), 0x53b8d2, 0.95, 2));
  root.add(line(points(clean, 0.55), 0xd9e9df, 0.62, 1));
  root.add(line(points(score, 1.25, scoreScale), 0xf0ad63, 0.9, 2));
  const grid = new THREE.GridHelper(7, 14, 0x345256, 0x20383b);
  grid.rotation.x = Math.PI / 2;
  grid.position.z = 0.55;
  root.add(grid);
  root.add(line([new THREE.Vector3(-3.5, -2.2, 0), new THREE.Vector3(3.5, -2.2, 0)], 0x91a8a9, 0.8));
  truth.forEach((active, index) => {
    if (!active) return;
    root.add(line([new THREE.Vector3(index * xScale - 3.5, -2.1, 1.55), new THREE.Vector3(index * xScale - 3.5, 1.8, 1.55)], 0xe36e79, 0.65, 1));
  });
  mask.forEach((active, index) => {
    if (!active) return;
    root.add(line([new THREE.Vector3(index * xScale - 3.5, -2.1, 1.85), new THREE.Vector3(index * xScale - 3.5, 1.2, 1.85)], 0x59d6a6, 0.9, 2));
  });
  scene.add(root);
  const animate = () => { orbit.update(); renderer.render(scene, camera); requestAnimationFrame(animate); };
  animate();
  sceneState = { renderer, camera, orbit, host };
}

function drawChart(canvas, series, colors, labels, yLabel) {
  const context = canvas.getContext("2d");
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth * ratio;
  const height = 300 * ratio;
  canvas.width = width; canvas.height = height;
  context.clearRect(0, 0, width, height);
  const maximum = Math.max(...series.flat().map((value) => Math.abs(value)), 1e-9);
  const pad = 34 * ratio;
  const plotWidth = width - pad * 1.5;
  const plotHeight = height - pad * 1.5;
  context.strokeStyle = "#31484a"; context.lineWidth = ratio;
  context.beginPath(); context.moveTo(pad, height - pad); context.lineTo(width - pad / 2, height - pad); context.stroke();
  series.forEach((values, seriesIndex) => {
    context.strokeStyle = colors[seriesIndex]; context.lineWidth = 1.6 * ratio; context.beginPath();
    values.forEach((value, index) => {
      const x = pad + (index / Math.max(values.length - 1, 1)) * plotWidth;
      const y = height / 2 - (value / maximum) * (plotHeight / 2);
      if (index === 0) context.moveTo(x, y); else context.lineTo(x, y);
    });
    context.stroke();
  });
  context.font = `${11 * ratio}px ui-sans-serif`; labels.forEach((label, index) => { context.fillStyle = colors[index]; context.fillText(label, pad + index * 115 * ratio, 18 * ratio); });
  context.fillStyle = "#83999a"; context.fillText(yLabel, 5, height / 2);
}

async function run() {
  $("status").textContent = "Running matched trial";
  $("run").disabled = true;
  try {
    const response = await fetch(`${API}/simulate?${query()}`);
    if (!response.ok) throw new Error(`API ${response.status}`);
    const data = await response.json();
    renderMetrics(data.metrics);
    renderSummary(data.metrics, data.detector);
    buildScene(data);
    $("score-label").textContent = data.score_label;
    drawChart($("evidence"), [data.samples.score, data.samples.truth, data.samples.mask], ["#f0ad63", "#e36e79", "#59d6a6"], ["wavelet evidence", "DME truth", "detector mask"], "evidence");
    drawChart($("comparison"), [data.samples.input, data.samples.clean], ["#53b8d2", "#d9e9df"], ["received", "clean model"], "amplitude");
    $("mse-label").textContent = `Detector: ${data.detector} · ${data.samples.index.length} plotted samples`;
    $("status").textContent = "Simulation synchronized";
  } catch (error) {
    $("status").textContent = `API unavailable: ${error.message}`;
  } finally {
    $("run").disabled = false;
  }
}

controls.forEach(([id]) => $(id).addEventListener("input", syncLabels));
$("detector").addEventListener("change", run);
$("samples").addEventListener("change", run);
$("run").addEventListener("click", run);
window.addEventListener("resize", () => { if (sceneState) { sceneState.renderer.setSize(sceneState.host.clientWidth, 530); sceneState.camera.aspect = sceneState.host.clientWidth / 530; sceneState.camera.updateProjectionMatrix(); } });
syncLabels();
run();
