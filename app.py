"""Interactive DME detection and NavIC PRN recovery workbench."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import torch
from plotly.subplots import make_subplots

from dme_sim.core import SimulationConfig, amplitude_detector, apply_blanking, generate_trial, gold_code, wavelet_detector
from dme_sim.receiver import blind_acquire_navic, gap_waveform_similarity, reconstruct_navic_in_place
from dme_sim.wavelet_model import event_metrics, expand_mask, make_wavelet_feature_bank, make_wavelet_features
from dme_sim.wavelet_sequence import WaveletSequenceDetector


ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "outputs" / "wavelet_sequence_detector.pt"
MODEL_WAVELETS = ["haar", "db4"]
MODEL_LEVEL = 3

st.set_page_config(page_title="DME Wavelet Detection & NavIC Recovery Workbench", page_icon="~", layout="wide")


@st.cache_resource
def load_model():
    if not CHECKPOINT.exists():
        return None
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model = WaveletSequenceDetector(input_channels=checkpoint.get("input_channels", len(MODEL_WAVELETS) * 6 + 2))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def stft_magnitude(signal: np.ndarray, sample_rate: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frame = min(128, signal.size)
    step = max(1, frame // 2)
    starts = np.arange(0, max(1, signal.size - frame + 1), step)
    windows = np.stack([signal[start : start + frame] for start in starts])
    spectrum = np.fft.rfft(windows * np.hanning(frame), axis=1)
    magnitude = 20 * np.log10(np.abs(spectrum) + 1e-8)
    frequencies = np.fft.rfftfreq(frame, 1 / sample_rate)
    return starts / sample_rate * 1000, frequencies / 1000, magnitude.T


def waveform_figure(trial, mask: np.ndarray, detector_name: str, reconstructed: np.ndarray | None = None) -> go.Figure:
    sample_rate = 4.092e6
    time = np.arange(trial.received.size) / sample_rate * 1000
    figure = go.Figure()
    figure.add_trace(go.Scattergl(x=time, y=trial.received, name="Received", line={"color": "#4ca6c8", "width": 1}))
    figure.add_trace(go.Scattergl(x=time, y=apply_blanking(trial.received, mask), name="Blanked (zeros)", line={"color": "#f0a35b", "width": 1}, visible="legendonly"))
    if reconstructed is not None:
        figure.add_trace(go.Scattergl(x=time, y=reconstructed, name="In-place recovered NavIC", line={"color": "#3fd4a5", "width": 1.3}))
    figure.add_trace(go.Scattergl(x=time, y=trial.clean, name="Clean reference", line={"color": "#dce7df", "width": 1}))
    figure.add_trace(go.Scattergl(x=time, y=mask.astype(float) * np.max(np.abs(trial.received)), name=f"{detector_name} mask", line={"color": "#e46d78", "width": 2}, opacity=0.35))
    for start, end in trial.truth_events:
        figure.add_vrect(x0=start / sample_rate * 1000, x1=end / sample_rate * 1000, fillcolor="#e46d78", opacity=0.12, line_width=0)
    figure.update_layout(height=430, template="plotly_dark", margin={"l": 10, "r": 10, "t": 35, "b": 10}, title="Received signal, clean reference, and in-place recovered NavIC", xaxis_title="Time (ms)", yaxis_title="Amplitude", legend={"orientation": "h"})
    return figure


def spectrogram_figure(trial) -> go.Figure:
    times, frequencies, magnitude = stft_magnitude(trial.received, 4.092e6)
    figure = go.Figure(go.Heatmap(x=times, y=frequencies, z=magnitude, colorscale="Viridis", colorbar={"title": "dB"}))
    figure.update_layout(height=430, template="plotly_dark", margin={"l": 10, "r": 10, "t": 35, "b": 10}, title="Input time-frequency energy", xaxis_title="Time (ms)", yaxis_title="Frequency (kHz)")
    return figure


def evidence_figure(trial, score: np.ndarray, mask: np.ndarray, label: str) -> go.Figure:
    time = np.arange(trial.received.size) / 4.092e6 * 1000
    normalized_score = score / (np.percentile(score, 99.5) + 1e-8)
    normalized_score = np.clip(normalized_score, 0, 1.2)
    figure = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, subplot_titles=(label, "Ground truth and applied mask"))
    figure.add_trace(go.Scattergl(x=time, y=normalized_score, name="Detector evidence", line={"color": "#f0a35b"}), row=1, col=1)
    figure.add_trace(go.Scattergl(x=time, y=trial.truth_mask.astype(float), name="DME truth", line={"color": "#e46d78", "shape": "hv"}), row=2, col=1)
    figure.add_trace(go.Scattergl(x=time, y=mask.astype(float), name="Detected mask", line={"color": "#3fd4a5", "shape": "hv"}), row=2, col=1)
    figure.update_layout(height=520, template="plotly_dark", margin={"l": 10, "r": 10, "t": 55, "b": 10}, legend={"orientation": "h"})
    figure.update_yaxes(range=[-0.05, 1.25], row=2, col=1)
    figure.update_xaxes(title_text="Time (ms)", row=2, col=1)
    return figure


def feature_figure(trial) -> go.Figure:
    features = make_wavelet_features(trial.received, "db4", level=3, pair_spacing=49, pulse_width=14)
    names = ["Envelope", "Detail 1", "Detail 2", "Detail 3", "Smoothed energy", "Pair support"]
    time = np.arange(trial.received.size) / 4.092e6 * 1000
    figure = go.Figure()
    for index, name in enumerate(names):
        figure.add_trace(go.Scattergl(x=time, y=features[:, index], name=name, visible="legendonly" if index else True))
    figure.update_layout(height=430, template="plotly_dark", margin={"l": 10, "r": 10, "t": 35, "b": 10}, title="db4 wavelet feature channels", xaxis_title="Time (ms)", yaxis_title="Robust normalized feature", legend={"orientation": "h"})
    return figure


def recovery_figure(unmitigated_acq, blanked_acq, oracle_acq) -> go.Figure:
    figure = make_subplots(rows=1, cols=2, subplot_titles=("PRN Correlation Peak (× Noise RMS)", "Satellite PRN Scan"))
    lags = blanked_acq.correlation_lags_chips if hasattr(blanked_acq, "correlation_lags_chips") else blanked_acq.lags_chips
    figure.add_trace(go.Scatter(x=lags, y=unmitigated_acq.correlation_profile, name="Unmitigated DME", line={"color": "#e46d78", "width": 2}), row=1, col=1)
    figure.add_trace(go.Scatter(x=lags, y=blanked_acq.correlation_profile, name="Recovered after blanking", line={"color": "#3fd4a5", "width": 2.5}), row=1, col=1)
    figure.add_trace(go.Scatter(x=lags, y=oracle_acq.correlation_profile, name="Oracle truth blanking", line={"color": "#dce7df", "width": 1.5, "dash": "dot"}), row=1, col=1)
    prns = sorted(blanked_acq.prn_scan_scores.keys())
    scores = [blanked_acq.prn_scan_scores[p] for p in prns]
    colors = ["#3fd4a5" if p == blanked_acq.detected_prn_id else "#4e5c57" for p in prns]
    figure.add_trace(go.Bar(x=[f"PRN {p}" for p in prns], y=scores, name="Peak / Noise RMS", marker_color=colors), row=1, col=2)
    figure.update_layout(height=430, template="plotly_dark", margin={"l": 10, "r": 10, "t": 45, "b": 10}, legend={"orientation": "h"})
    figure.update_xaxes(title_text="Code phase offset (chips)", row=1, col=1)
    figure.update_yaxes(title_text="Correlation / Noise RMS", row=1, col=1)
    figure.update_yaxes(title_text="Peak / Noise RMS", row=1, col=2)
    return figure


def metrics(mask: np.ndarray, trial, config: SimulationConfig) -> dict[str, float]:
    event = event_metrics(mask, trial.truth_mask, trial.truth_events)
    blanked = apply_blanking(trial.received, mask)
    prn_codes = {pid: gold_code(pid, config.code_length) for pid in range(1, 5)}
    recovered_acq = blind_acquire_navic(blanked, prn_codes, config.sample_rate, config.chip_rate, config.if_frequency, center_offset=trial.code_offset)
    unmitigated_acq = blind_acquire_navic(trial.received, prn_codes, config.sample_rate, config.chip_rate, config.if_frequency, center_offset=trial.code_offset)
    rec_result = reconstruct_navic_in_place(trial.received, mask, prn_codes, config.sample_rate, config.chip_rate, config.if_frequency, acquisition=recovered_acq)
    reconstructed_acq = blind_acquire_navic(rec_result.reconstructed, prn_codes, config.sample_rate, config.chip_rate, config.if_frequency, center_offset=trial.code_offset)
    original_power = np.mean((trial.received[trial.truth_mask] - trial.clean[trial.truth_mask]) ** 2)
    residual_power = np.mean((rec_result.reconstructed[trial.truth_mask] - trial.clean[trial.truth_mask]) ** 2)
    return {
        "Detection probability": float(np.mean(mask[trial.truth_mask])),
        "False alarm rate": float(np.mean(mask[~trial.truth_mask])),
        "Gap NavIC match": gap_waveform_similarity(rec_result.reconstructed, trial.clean, trial.truth_mask),
        "Residual interference power": float(residual_power / max(original_power, 1e-12)),
        "Post-corr SNR (dB)": reconstructed_acq.post_corr_snr_db,
        "SNR recovery (dB)": reconstructed_acq.post_corr_snr_db - unmitigated_acq.post_corr_snr_db,
        "Effective C/N0 (dB-Hz)": reconstructed_acq.effective_cn0_dbhz,
        "Peak / Noise RMS": float(np.max(reconstructed_acq.correlation_profile)),
    }


def detect(trial, detector_name: str, pair_spacing: int, pulse_width: int, threshold_scale: float, guard: int):
    if detector_name == "amplitude":
        return amplitude_detector(trial.received, guard=guard)
    if detector_name in {"db2", "db4"}:
        return wavelet_detector(trial.received, detector_name, level=3, threshold_scale=threshold_scale, guard=guard)
    loaded = load_model()
    if loaded is None:
        raise FileNotFoundError(f"Missing trained checkpoint: {CHECKPOINT}")
    model, checkpoint = loaded
    features = make_wavelet_feature_bank(
        trial.received,
        checkpoint["wavelets"],
        checkpoint["level"],
        pair_spacing,
        pulse_width,
        trial.config.sample_rate if hasattr(trial, "config") else 4.092e6,
        trial.config.dme_if_frequency if hasattr(trial, "config") else 450e3,
    )
    with torch.no_grad():
        probabilities = torch.sigmoid(model(torch.from_numpy(features.T).unsqueeze(0))).squeeze(0).numpy()
    mask = expand_mask(probabilities >= checkpoint["threshold"], checkpoint.get("guard", 1))
    return mask, probabilities


def main() -> None:
    st.title("DME Wavelet Detection & NavIC Recovery Workbench")
    st.caption("Simulates a Gold-code NavIC signal (PRN, code delay, Doppler, and bit) and recovers it via PRN×Doppler acquisition after DME blanking.")
    with st.sidebar.form("controls"):
        st.header("Trial controls")
        samples = st.select_slider("Samples", options=[2048, 4096, 8192], value=4096)
        snr_db = st.slider("AWGN SNR (dB)", -15.0, -5.0, -10.0, 1.0)
        dme_snr_db = st.slider("Received DME-to-signal power (dB)", 18.0, 30.0, 18.0, 1.0)
        st.caption("Pulse: 3.5 μs nominal (14 samples at half amplitude). X-code pair spacing: 12 μs (49 samples).")
        st.caption("Equivalent baseband models a 1176.0 MHz DME reply against NavIC L5 at 1176.45 MHz.")
        dme_events = st.selectbox("Pulse pairs in this trial", [None, 1, 2, 3], format_func=lambda value: "Random ground replies" if value is None else f"{value} pair" if value == 1 else f"{value} pairs")
        seed = st.number_input("Random seed", min_value=0, max_value=99999999, value=20260930, step=1)
        detector_name = st.selectbox("Active detector", ["learned wavelet", "db4", "db2", "amplitude"])
        threshold_scale = st.slider("Classical wavelet threshold", 3.0, 12.0, 7.0, 0.5)
        guard = st.slider("Classical guard (samples)", 0, 20, 5)
        submitted = st.form_submit_button("Generate matched trial", type="primary", use_container_width=True)
    if "trial_parameters" not in st.session_state or len(st.session_state.trial_parameters) != 5 or submitted:
        st.session_state.trial_parameters = (samples, snr_db, dme_snr_db, dme_events, int(seed))
    samples, snr_db, dme_snr_db, dme_events, seed = st.session_state.trial_parameters
    dme_width, dme_spacing = 14, 49
    config = SimulationConfig(samples=samples, dme_width=dme_width, dme_spacing=dme_spacing, dme_events=dme_events)

    navic_rng = np.random.default_rng(int(seed) ^ 0x5A5A5A)
    prn_id = int(navic_rng.integers(1, 5))
    spc = int(round(config.sample_rate / config.chip_rate))
    period = config.code_length * spc
    code_offset = int(navic_rng.integers(0, period))
    doppler_hz = float(navic_rng.uniform(0.0, 4000.0)) if config.if_frequency == 0.0 else float(navic_rng.uniform(-4000.0, 4000.0))
    data_bit = int(navic_rng.choice([-1, 1]))
    trial = generate_trial(
        config,
        np.random.default_rng(seed),
        snr_db,
        dme_snr_db,
        prn_id=prn_id,
        code_offset=code_offset,
        doppler_hz=doppler_hz,
        data_bit=data_bit,
        use_gold_code=True,
    )

    active_name = detector_name.replace(" ", "_")
    if detector_name == "learned wavelet" and load_model() is None:
        st.error("The trained wavelet checkpoint is missing. Run train_wavelet_sequence.py first.")
        return
    mask, score = detect(trial, active_name, dme_spacing, dme_width, threshold_scale, guard)
    current_metrics = metrics(mask, trial, config)
    metric_items = list(current_metrics.items())
    for row_start in range(0, len(metric_items), 4):
        cols = st.columns(4)
        for column, (label, value) in zip(cols, metric_items[row_start : row_start + 4]):
            if "probability" in label or "rate" in label or "detection" in label or "power" in label or "match" in label:
                format_value = f"{value:.1%}"
            elif "recovery" in label:
                format_value = f"{value:+.2f} dB"
            elif "dB" in label or "RMS" in label:
                format_value = f"{value:.2f}"
            else:
                format_value = f"{value:.3f}"
            column.metric(label, format_value)

    blanked = apply_blanking(trial.received, mask)
    prn_codes = {pid: gold_code(pid, config.code_length) for pid in range(1, 5)}
    recovered_acq = blind_acquire_navic(blanked, prn_codes, config.sample_rate, config.chip_rate, config.if_frequency, center_offset=trial.code_offset)
    rec_result = reconstruct_navic_in_place(trial.received, mask, prn_codes, config.sample_rate, config.chip_rate, config.if_frequency, acquisition=recovered_acq)
    reconstructed_acq = blind_acquire_navic(rec_result.reconstructed, prn_codes, config.sample_rate, config.chip_rate, config.if_frequency, center_offset=trial.code_offset)
    unmitigated_acq = blind_acquire_navic(trial.received, prn_codes, config.sample_rate, config.chip_rate, config.if_frequency, center_offset=trial.code_offset)
    oracle_acq = blind_acquire_navic(apply_blanking(trial.received, trial.truth_mask), prn_codes, config.sample_rate, config.chip_rate, config.if_frequency, center_offset=trial.code_offset)

    st.info(
        f"Transmitted: PRN {trial.prn_id} | Delay {trial.code_offset} | Doppler {trial.doppler_hz:+.0f} Hz | Bit {trial.data_bit:+d}  ||  "
        f"Recovered: PRN {recovered_acq.detected_prn_id} | Delay {recovered_acq.detected_offset_samples} | "
        f"Doppler {recovered_acq.detected_doppler_hz:+.0f} Hz | Bit {recovered_acq.detected_data_bit:+d}"
    )

    overview, recovery_tab, evidence, comparison = st.tabs(["Signal overview", "NavIC recovery", "Wavelet evidence", "Detector comparison"])
    with overview:
        left, right = st.columns(2)
        with left:
            st.plotly_chart(spectrogram_figure(trial), use_container_width=True)
        with right:
            st.plotly_chart(waveform_figure(trial, mask, detector_name, reconstructed=rec_result.reconstructed), use_container_width=True)
    with recovery_tab:
        st.plotly_chart(recovery_figure(unmitigated_acq, reconstructed_acq, oracle_acq), use_container_width=True)
    with evidence:
        st.plotly_chart(evidence_figure(trial, score, mask, f"{detector_name} evidence"), use_container_width=True)
        st.plotly_chart(feature_figure(trial), use_container_width=True)
    with comparison:
        rows = []
        for name in ("amplitude", "db2", "db4"):
            comparison_mask, _ = detect(trial, name, dme_spacing, dme_width, threshold_scale, guard)
            result = metrics(comparison_mask, trial, config)
            result["Detector"] = name
            rows.append(result)
        if load_model() is not None:
            learned_mask, _ = detect(trial, "learned_wavelet", dme_spacing, dme_width, threshold_scale, guard)
            result = metrics(learned_mask, trial, config)
            result["Detector"] = "learned wavelet"
            rows.append(result)
        st.dataframe(rows, use_container_width=True, hide_index=True)
        col_a, col_b = st.columns(2)
        with col_a:
            figure = go.Figure()
            for row in rows:
                figure.add_trace(go.Bar(name=row["Detector"], x=["Detection", "False alarm", "Gap NavIC match"], y=[row["Detection probability"], row["False alarm rate"], row["Gap NavIC match"]]))
            figure.update_layout(barmode="group", height=380, template="plotly_dark", title="Detection rates on this trial", yaxis={"range": [0, 1], "title": "Rate"})
            st.plotly_chart(figure, use_container_width=True)
        with col_b:
            snr_fig = go.Figure()
            for row in rows:
                snr_fig.add_trace(go.Bar(name=row["Detector"], x=["Post-corr SNR (dB)", "Effective C/N0 (dB-Hz)"], y=[row["Post-corr SNR (dB)"], row["Effective C/N0 (dB-Hz)"]]))
            snr_fig.update_layout(barmode="group", height=380, template="plotly_dark", title="NavIC post-correlation recovery", yaxis={"title": "dB / dB-Hz"})
            st.plotly_chart(snr_fig, use_container_width=True)


if __name__ == "__main__":
    main()
