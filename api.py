"""Detection and NavIC PRN recovery API for the wavelet workbench."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

from dme_sim.core import SimulationConfig, amplitude_detector, apply_blanking, generate_trial, wavelet_detector
from dme_sim.receiver import acquire_navic_signal, despread_prompt, recover_navic_signal
from dme_sim.wavelet_model import event_metrics, expand_mask, make_wavelet_feature_bank
from dme_sim.wavelet_sequence import WaveletSequenceDetector


ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "outputs" / "wavelet_sequence_detector.pt"

app = FastAPI(title="DME Wavelet Detection & NavIC Recovery API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@lru_cache(maxsize=1)
def load_detector():
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model = WaveletSequenceDetector(input_channels=checkpoint.get("input_channels", len(checkpoint["wavelets"]) * 6 + 2))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def detection_metrics(mask: np.ndarray, trial, config: SimulationConfig) -> tuple[dict[str, float], dict[str, Any]]:
    event = event_metrics(mask, trial.truth_mask, trial.truth_events)
    blanked, recovered_acq, unmitigated_acq = recover_navic_signal(
        trial.received,
        mask,
        trial.clean,
        trial.code,
        config.sample_rate,
        config.chip_rate,
        config.if_frequency,
    )
    oracle_blanked = apply_blanking(trial.received, trial.truth_mask)
    oracle_acq = acquire_navic_signal(
        oracle_blanked,
        trial.clean,
        trial.code,
        config.sample_rate,
        config.chip_rate,
        config.if_frequency,
    )
    prompt_symbols = despread_prompt(
        blanked,
        trial.code,
        config.sample_rate,
        config.chip_rate,
        config.if_frequency,
        offset=recovered_acq.detected_offset_samples,
    )
    original_interference_power = float(np.mean((trial.received[trial.truth_mask] - trial.clean[trial.truth_mask]) ** 2))
    residual_interference_power = float(np.mean((blanked[trial.truth_mask] - trial.clean[trial.truth_mask]) ** 2))
    metrics = {
        "detection_probability": float(np.mean(mask[trial.truth_mask])),
        "false_alarm_rate": float(np.mean(mask[~trial.truth_mask])),
        "marked_ratio": float(np.mean(mask)),
        "event_detection_rate": event["event_detection_rate"],
        "false_event_count": event["false_event_count"],
        "blanked_sample_count": float(np.count_nonzero(mask)),
        "residual_interference_power_ratio": residual_interference_power / max(original_interference_power, 1e-12),
        "post_corr_snr_db": recovered_acq.post_corr_snr_db,
        "unmitigated_post_corr_snr_db": unmitigated_acq.post_corr_snr_db,
        "snr_recovery_db": recovered_acq.post_corr_snr_db - unmitigated_acq.post_corr_snr_db,
        "effective_cn0_dbhz": recovered_acq.effective_cn0_dbhz,
        "acquisition_success": float(recovered_acq.acquisition_success),
        "peak_to_next_ratio": recovered_acq.peak_to_next_ratio,
        "prompt_amplitude_ratio": recovered_acq.prompt_amplitude_ratio,
        "code_phase_error_chips": recovered_acq.code_phase_error_chips,
    }
    recovery = {
        "lags_chips": recovered_acq.correlation_lags_chips.tolist(),
        "blanked_corr": recovered_acq.correlation_profile.tolist(),
        "unmitigated_corr": unmitigated_acq.correlation_profile.tolist(),
        "oracle_corr": oracle_acq.correlation_profile.tolist(),
        "prompt_symbols": prompt_symbols.tolist(),
        "early_prompt_late_error_chips": recovered_acq.early_prompt_late_error_chips,
        "unmitigated": {
            "post_corr_snr_db": unmitigated_acq.post_corr_snr_db,
            "effective_cn0_dbhz": unmitigated_acq.effective_cn0_dbhz,
            "acquisition_success": unmitigated_acq.acquisition_success,
            "peak_to_next_ratio": unmitigated_acq.peak_to_next_ratio,
            "code_phase_error_chips": unmitigated_acq.code_phase_error_chips,
        },
        "oracle": {
            "post_corr_snr_db": oracle_acq.post_corr_snr_db,
            "effective_cn0_dbhz": oracle_acq.effective_cn0_dbhz,
            "acquisition_success": oracle_acq.acquisition_success,
            "peak_to_next_ratio": oracle_acq.peak_to_next_ratio,
        },
    }
    return metrics, recovery


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/simulate")
def simulate(
    samples: int = 4096,
    snr_db: float = Query(-10, ge=-15, le=-5),
    dme_snr_db: float = Query(18, ge=18, le=30),
    dme_width: int = Query(14, ge=13, le=16),
    dme_spacing: int = Query(49, ge=49, le=49),
    dme_events: int | None = Query(None, ge=1, le=3),
    detector: str = "learned",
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
        features = make_wavelet_feature_bank(
            trial.received,
            checkpoint["wavelets"],
            checkpoint["level"],
            dme_spacing,
            dme_width,
            config.sample_rate,
            config.dme_if_frequency,
        )
        with torch.no_grad():
            probabilities = torch.sigmoid(model(torch.from_numpy(features.T).unsqueeze(0))).squeeze(0).numpy()
        mask = expand_mask(probabilities >= checkpoint["threshold"], checkpoint.get("guard", 1))
        score = probabilities
        score_label = "Learned Haar + db4 wavelet probability"
    metrics, recovery = detection_metrics(mask, trial, config)
    blanked = apply_blanking(trial.received, mask)
    stride = max(1, samples // 1800)
    indices = np.arange(0, samples, stride)
    return {
        "sample_rate": config.sample_rate,
        "score_label": score_label,
        "detector": detector,
        "metrics": metrics,
        "recovery": recovery,
        "events": [[int(start), int(end)] for start, end in trial.truth_events],
        "samples": {
            "index": indices.tolist(),
            "input": trial.received[indices].tolist(),
            "blanked": blanked[indices].tolist(),
            "clean": trial.clean[indices].tolist(),
            "truth": trial.truth_mask[indices].astype(int).tolist(),
            "mask": mask[indices].astype(int).tolist(),
            "score": score[indices].tolist(),
        },
    }
