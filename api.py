"""JSON API for the Three.js signal-recovery workbench."""

from __future__ import annotations

from typing import Any

import numpy as np
import pywt
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from dme_sim.core import (
    SimulationConfig,
    acquire,
    amplitude_detector,
    apply_blank,
    apply_soft_weight,
    generate_trial,
    reconstruct_navic,
    receiver_metrics,
    wavelet_detector,
    wavelet_shrink,
)

app = FastAPI(title="NavIC DME Recovery API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def _wavelets() -> list[str]:
    families = ("haar", "db", "sym", "coif", "bior", "rbio", "dmey")
    return [name for name in pywt.wavelist(kind="discrete") if name == "haar" or name.startswith(families[1:]) or name in ("bior1.1", "rbio1.1", "dmey")]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/wavelets")
def wavelets() -> dict[str, list[str]]:
    return {"wavelets": _wavelets()}


@app.get("/simulate")
def simulate(
    samples: int = 4096,
    if_frequency_khz: float = 250,
    snr_db: float = -10,
    dme_snr_db: float = 18,
    dme_width: int = 14,
    dme_spacing: int = 49,
    dme_events: int = 3,
    wavelet: str = "haar",
    level: int = 3,
    threshold_scale: float = 7,
    guard: int = 5,
    mitigation: str = "shrink",
    seed: int = 20260930,
) -> dict[str, Any]:
    config = SimulationConfig(samples=samples, if_frequency=if_frequency_khz * 1000, dme_width=dme_width, dme_spacing=dme_spacing, dme_events=dme_events)
    trial = generate_trial(config, np.random.default_rng(seed), snr_db, dme_snr_db)
    if wavelet == "amplitude":
        mask, score = amplitude_detector(trial.received, guard=guard)
        score_label = "Amplitude envelope"
    else:
        mask, score = wavelet_detector(trial.received, wavelet, level=level, threshold_scale=threshold_scale, guard=guard)
        score_label = f"{wavelet} detail energy"
    blanked = apply_blank(trial.received, mask)
    recovered = reconstruct_navic(trial.received, mask, trial.code, config.sample_rate, config.if_frequency)
    soft = apply_soft_weight(trial.received, score)
    shrink = wavelet_shrink(trial.received, wavelet if wavelet != "amplitude" else "db4", level=level)
    outputs = {"blank": blanked, "reconstruct": recovered, "soft": soft, "shrink": shrink}
    output = outputs.get(mitigation, recovered)
    acquired, peak_index, acquisition_peak = acquire(output, trial.clean)
    metrics = receiver_metrics(trial.clean, output, trial.truth_mask)
    metrics.update(
        detection_probability=float(np.mean(mask[trial.truth_mask])),
        false_alarm_rate=float(np.mean(mask[~trial.truth_mask])),
        blanking_ratio=float(np.mean(mask)),
        acquisition_success=bool(acquired),
        acquisition_peak=acquisition_peak,
        peak_index=peak_index,
        blank_mse=float(np.mean((blanked - trial.clean) ** 2)),
        recovery_mse=float(np.mean((recovered - trial.clean) ** 2)),
        soft_mse=float(np.mean((soft - trial.clean) ** 2)),
        shrink_mse=float(np.mean((shrink - trial.clean) ** 2)),
    )
    stride = max(1, samples // 1800)
    indices = np.arange(0, samples, stride)
    return {
        "sample_rate": config.sample_rate,
        "if_frequency": config.if_frequency,
        "score_label": score_label,
        "metrics": metrics,
        "samples": {
            "index": indices.tolist(),
            "input": trial.received[indices].tolist(),
            "blank": blanked[indices].tolist(),
            "reconstruct": recovered[indices].tolist(),
            "soft": soft[indices].tolist(),
            "output": output[indices].tolist(),
            "clean": trial.clean[indices].tolist(),
            "truth": trial.truth_mask[indices].astype(int).tolist(),
            "mask": mask[indices].astype(int).tolist(),
            "score": score[indices].tolist(),
            "error": (output - trial.clean)[indices].tolist(),
        },
    }
