"""Interactive 3D signal and mitigation workbench."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy.signal import stft

from dme_sim.core import (
    SimulationConfig,
    acquire,
    amplitude_detector,
    apply_blank,
    generate_trial,
    receiver_metrics,
    wavelet_detector,
)


st.set_page_config(page_title="NavIC DME Workbench", page_icon="~", layout="wide")


def _style() -> None:
    st.markdown(
        """
        <style>
        .block-container { max-width: 1500px; padding-top: 2rem; }
        [data-testid="stMetricValue"] { font-size: 1.35rem; }
        .hero { border-left: 4px solid #00b3b8; padding: 0.3rem 1rem; margin-bottom: 1rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _controls() -> dict[str, object]:
    with st.sidebar:
        st.header("Experiment controls")
        st.caption("Change parameters, then press Run simulation to regenerate the matching input/output views.")
        run = st.button("Run simulation", type="primary", width="stretch")
        st.subheader("Signal")
        samples = st.select_slider("Samples", options=[4096, 8192, 16384], value=8192)
        if_frequency = st.slider("IF frequency (kHz)", 50, 900, 250, 10)
        snr_db = st.slider("AWGN SNR (dB)", -25.0, 5.0, -10.0, 1.0)
        st.subheader("DME interference")
        dme_snr_db = st.slider("DME power above signal (dB)", 6.0, 30.0, 18.0, 1.0)
        dme_width = st.slider("Pulse width (samples)", 4, 40, 14)
        dme_spacing = st.slider("Pulse-pair spacing (samples)", 20, 100, 49)
        dme_events = st.slider("DME events", 1, 6, 3)
        st.subheader("Detector")
        detector_name = st.selectbox("Active detector", ["db4", "db2", "amplitude"])
        wavelet_level = st.slider("Wavelet level", 1, 5, 3)
        threshold_scale = st.slider("Wavelet threshold scale", 3.0, 12.0, 7.0, 0.5)
        guard = st.slider("Blanking guard (samples)", 0, 20, 5)
        seed = st.number_input("Random seed", min_value=0, max_value=99999999, value=20260930, step=1)
    return locals()


def _run(parameters: dict[str, object]) -> dict[str, object]:
    config = SimulationConfig(
        samples=int(parameters["samples"]),
        if_frequency=float(parameters["if_frequency"]) * 1000,
        dme_width=int(parameters["dme_width"]),
        dme_spacing=int(parameters["dme_spacing"]),
        dme_events=int(parameters["dme_events"]),
    )
    trial = generate_trial(config, np.random.default_rng(int(parameters["seed"])), float(parameters["snr_db"]), float(parameters["dme_snr_db"]))
    detector_name = str(parameters["detector_name"])
    if detector_name == "amplitude":
        mask, score = amplitude_detector(trial.received, guard=int(parameters["guard"]))
        score_label = "Amplitude envelope"
    else:
        mask, score = wavelet_detector(
            trial.received,
            detector_name,
            level=int(parameters["wavelet_level"]),
            threshold_scale=float(parameters["threshold_scale"]),
            guard=int(parameters["guard"]),
        )
        score_label = f"{detector_name} detail energy"
    output = apply_blank(trial.received, mask)
    acquired, peak_index, acquisition_peak = acquire(output, trial.clean)
    metrics = receiver_metrics(trial.clean, output, trial.truth_mask)
    metrics.update(
        detection_probability=float(np.mean(mask[trial.truth_mask])),
        false_alarm_rate=float(np.mean(mask[~trial.truth_mask])),
        blanking_ratio=float(np.mean(mask)),
        acquisition_success=acquired,
        acquisition_peak=acquisition_peak,
        peak_index=peak_index,
    )
    comparison = {}
    for name in ("amplitude", "db2", "db4"):
        if name == "amplitude":
            comparison_mask, _ = amplitude_detector(trial.received, guard=int(parameters["guard"]))
        else:
            comparison_mask, _ = wavelet_detector(trial.received, name, level=int(parameters["wavelet_level"]), threshold_scale=float(parameters["threshold_scale"]), guard=int(parameters["guard"]))
        comparison[name] = (float(np.mean(comparison_mask[trial.truth_mask])), float(np.mean(comparison_mask)), float(np.mean(~comparison_mask)))
    return {"config": config, "trial": trial, "mask": mask, "score": score, "score_label": score_label, "output": output, "metrics": metrics, "comparison": comparison}


def _surface(signal: np.ndarray, sample_rate: float, title: str) -> go.Figure:
    nperseg = min(256, signal.size)
    frequencies, times, values = stft(signal, fs=sample_rate, nperseg=nperseg, noverlap=nperseg // 2, boundary=None)
    magnitude = 20 * np.log10(np.abs(values) + 1e-8)
    step = max(1, magnitude.shape[1] // 300)
    figure = go.Figure(go.Surface(x=times[::step], y=frequencies / 1000, z=magnitude[:, ::step], colorscale="Tealgrn", showscale=True, colorbar={"title": "dB"}))
    figure.update_layout(title=title, height=500, margin={"l": 0, "r": 0, "t": 45, "b": 0}, scene={"xaxis_title": "Time (s)", "yaxis_title": "Frequency (kHz)", "zaxis_title": "Magnitude (dB)"})
    return figure


def _waveform(signal: np.ndarray, sample_rate: float, title: str, color: str) -> go.Figure:
    time = np.arange(signal.size) / sample_rate * 1000
    figure = go.Figure(go.Scattergl(x=time, y=signal, mode="lines", line={"color": color, "width": 1}, name=title))
    figure.update_layout(title=title, height=280, margin={"l": 0, "r": 0, "t": 45, "b": 0}, xaxis_title="Time (ms)", yaxis_title="Amplitude")
    return figure


def _mask_plot(trial, mask: np.ndarray, score: np.ndarray, sample_rate: float, score_label: str) -> go.Figure:
    time = np.arange(trial.received.size) / sample_rate * 1000
    figure = go.Figure()
    figure.add_trace(go.Scattergl(x=time, y=score / (np.max(score) + 1e-12), name=score_label, line={"color": "#00a6a6"}))
    figure.add_trace(go.Scattergl(x=time, y=trial.truth_mask.astype(float), name="DME truth", line={"color": "#e67e22", "dash": "dot"}))
    figure.add_trace(go.Scattergl(x=time, y=mask.astype(float), name="Applied blanking", line={"color": "#d94f70"}))
    figure.update_layout(title="Detector score, injected DME, and applied mask", height=320, margin={"l": 0, "r": 0, "t": 45, "b": 0}, xaxis_title="Time (ms)", yaxis_title="Normalized value", yaxis={"range": [-0.05, 1.05]})
    return figure


def main() -> None:
    _style()
    parameters = _controls()
    if "result" not in st.session_state or parameters["run"]:
        st.session_state.result = _run(parameters)
    result = st.session_state.result
    config = result["config"]
    trial = result["trial"]
    metrics = result["metrics"]
    st.markdown('<div class="hero"><h1>NavIC L5 DME Mitigation Workbench</h1><p>Interactive input/output visualization for selective interference detection and blanking.</p></div>', unsafe_allow_html=True)
    st.caption(f"Active detector: {parameters['detector_name']} | Sample rate: {config.sample_rate / 1e6:.3f} Msps | Seed: {parameters['seed']}")
    metric_columns = st.columns(6)
    metric_columns[0].metric("Detection", f"{metrics['detection_probability']:.1%}")
    metric_columns[1].metric("False alarm", f"{metrics['false_alarm_rate']:.1%}")
    metric_columns[2].metric("Blanking", f"{metrics['blanking_ratio']:.1%}")
    metric_columns[3].metric("Preservation", f"{metrics['signal_preservation_ratio']:.1%}")
    metric_columns[4].metric("C/N0 proxy", f"{metrics['cn0_proxy_db']:.2f} dB")
    metric_columns[5].metric("Acquisition", "PASS" if metrics["acquisition_success"] else "FAIL")
    st.subheader("Input signal")
    input_left, input_right = st.columns(2)
    with input_left:
        st.plotly_chart(_surface(trial.received, config.sample_rate, "Input: received signal time-frequency surface"), width="stretch")
    with input_right:
        st.plotly_chart(_waveform(trial.received, config.sample_rate, "Input waveform: NavIC-like signal + noise + DME", "#176b87"), width="stretch")
    st.subheader("Detector and contamination map")
    st.plotly_chart(_mask_plot(trial, result["mask"], result["score"], config.sample_rate, result["score_label"]), width="stretch")
    st.subheader("Output after selective blanking")
    output_left, output_right = st.columns(2)
    with output_left:
        st.plotly_chart(_surface(result["output"], config.sample_rate, "Output: mitigated signal time-frequency surface"), width="stretch")
    with output_right:
        st.plotly_chart(_waveform(result["output"], config.sample_rate, "Output waveform: retained samples + blanked regions", "#d94f70"), width="stretch")
    st.subheader("Detector match-up on this exact trial")
    table = [{"method": name, "DME detection": values[0], "blanking ratio": values[1], "signal preservation": values[2]} for name, values in result["comparison"].items()]
    st.dataframe(table, width="stretch", hide_index=True, column_config={"DME detection": st.column_config.ProgressColumn(format="%0.1f", min_value=0, max_value=1), "blanking ratio": st.column_config.ProgressColumn(format="%0.1f", min_value=0, max_value=1), "signal preservation": st.column_config.ProgressColumn(format="%0.1f", min_value=0, max_value=1)})
    with st.expander("What the 3D plot means"):
        st.write("The horizontal axis is time, the vertical axis is frequency, and surface height/color is short-time spectral magnitude. Compare the input surface with the output surface to see where high-energy DME content is reduced. The output is the exact array used for the acquisition metric above.")


if __name__ == "__main__":
    main()
