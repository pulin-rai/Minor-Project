"""Detection-only API for the Three.js wavelet workbench."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from dme_sim.core import SimulationConfig, amplitude_detector, generate_trial, wavelet_detector
from dme_sim.wavelet_model import event_metrics, expand_mask, make_wavelet_feature_bank
from dme_sim.wavelet_sequence import WaveletSequenceDetector


ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "outputs" / "wavelet_sequence_detector.pt"

app = FastAPI(title="DME Wavelet Detection API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@lru_cache(maxsize=1)
def load_detector():
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model = WaveletSequenceDetector(input_channels=len(checkpoint["wavelets"]) * 6)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def detection_metrics(mask: np.ndarray, trial) -> dict[str, float]:
    event = event_metrics(mask, trial.truth_mask, trial.truth_events)
    return {
        "detection_probability": float(np.mean(mask[trial.truth_mask])),
        "false_alarm_rate": float(np.mean(mask[~trial.truth_mask])),
        "marked_ratio": float(np.mean(mask)),
        "event_detection_rate": event["event_detection_rate"],
        "false_event_count": event["false_event_count"],
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/simulate")
def simulate(
    samples: int = 4096,
    snr_db: float = -10,
    dme_snr_db: float = 18,
    dme_width: int = 14,
    dme_spacing: int = 49,
    dme_events: int = 3,
    detector: str = "learned",
    wavelet: str = "db4",
    threshold_scale: float = 7,
    guard: int = 5,
    seed: int = 20260930,
) -> dict[str, Any]:
    config = SimulationConfig(samples=samples, dme_width=dme_width, dme_spacing=dme_spacing, dme_events=dme_events)
    trial = generate_trial(config, np.random.default_rng(seed), snr_db, dme_snr_db)
    if detector == "amplitude":
        mask, score = amplitude_detector(trial.received, guard=guard)
        score_label = "Amplitude envelope"
    elif detector in {"db2", "db4"}:
        mask, score = wavelet_detector(trial.received, detector, level=3, threshold_scale=threshold_scale, guard=guard)
        score_label = f"{detector} detail energy"
    else:
        model, checkpoint = load_detector()
        features = make_wavelet_feature_bank(trial.received, checkpoint["wavelets"], checkpoint["level"], dme_spacing, dme_width)
        with torch.no_grad():
            probabilities = torch.sigmoid(model(torch.from_numpy(features.T).unsqueeze(0))).squeeze(0).numpy()
        mask = expand_mask(probabilities >= checkpoint["threshold"], checkpoint.get("guard", 2))
        score = probabilities
        score_label = "Learned Haar + db4 wavelet probability"
    metrics = detection_metrics(mask, trial)
    stride = max(1, samples // 1800)
    indices = np.arange(0, samples, stride)
    return {
        "sample_rate": config.sample_rate,
        "score_label": score_label,
        "detector": detector,
        "metrics": metrics,
        "events": [[int(start), int(end)] for start, end in trial.truth_events],
        "samples": {
            "index": indices.tolist(),
            "input": trial.received[indices].tolist(),
            "clean": trial.clean[indices].tolist(),
            "truth": trial.truth_mask[indices].astype(int).tolist(),
            "mask": mask[indices].astype(int).tolist(),
            "score": score[indices].tolist(),
        },
    }
