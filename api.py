"""Detection and blind NavIC PRN recovery API for the wavelet workbench."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

from dme_sim.core import (
    SimulationConfig,
    _robust_threshold,
    amplitude_detector,
    apply_blanking,
    generate_trial,
    gold_code,
    wavelet_detector,
)
from dme_sim.receiver import blind_acquire_navic, gap_waveform_similarity, reconstruct_navic_in_place
from dme_sim.wavelet_model import event_metrics, expand_mask, make_wavelet_feature_bank
from dme_sim.wavelet_sequence import WaveletSequenceDetector


ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "outputs" / "wavelet_sequence_detector.pt"

app = FastAPI(title="DME Wavelet Detection & Blind NavIC Recovery API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@lru_cache(maxsize=1)
def load_detector():
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model = WaveletSequenceDetector(input_channels=checkpoint.get("input_channels", len(checkpoint["wavelets"]) * 6 + 2))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def detection_and_blind_recovery(
    mask: np.ndarray,
    trial,
    config: SimulationConfig,
) -> tuple[dict[str, float], dict[str, Any]]:
    event = event_metrics(mask, trial.truth_mask, trial.truth_events)
    blanked = apply_blanking(trial.received, mask)
    oracle_blanked = apply_blanking(trial.received, trial.truth_mask)

    prn_codes = {pid: gold_code(pid, config.code_length) for pid in range(1, 5)}
    samples_per_chip = int(round(config.sample_rate / config.chip_rate))
    period = config.code_length * samples_per_chip

    recovered_acq = blind_acquire_navic(
        blanked,
        prn_codes,
        config.sample_rate,
        config.chip_rate,
        config.if_frequency,
        center_offset=trial.code_offset,
    )
    unmitigated_acq = blind_acquire_navic(
        trial.received,
        prn_codes,
        config.sample_rate,
        config.chip_rate,
        config.if_frequency,
        center_offset=trial.code_offset,
    )
    oracle_acq = blind_acquire_navic(
        oracle_blanked,
        prn_codes,
        config.sample_rate,
        config.chip_rate,
        config.if_frequency,
        center_offset=trial.code_offset,
    )
    rec_result = reconstruct_navic_in_place(
        trial.received,
        mask,
        prn_codes,
        config.sample_rate,
        config.chip_rate,
        config.if_frequency,
        acquisition=recovered_acq,
    )
    reconstructed_acq = blind_acquire_navic(
        rec_result.reconstructed,
        prn_codes,
        config.sample_rate,
        config.chip_rate,
        config.if_frequency,
        center_offset=trial.code_offset,
    )

    prn_match = recovered_acq.detected_prn_id == trial.prn_id
    raw_err = (recovered_acq.detected_offset_samples - trial.code_offset + period // 2) % period - period // 2
    code_error_chips = float(raw_err / samples_per_chip)
    acquisition_success = bool(prn_match and abs(raw_err) <= samples_per_chip // 2)
    doppler_error_hz = float(recovered_acq.detected_doppler_hz - trial.doppler_hz)
    bit_match = recovered_acq.detected_data_bit == trial.data_bit

    unm_prn_match = unmitigated_acq.detected_prn_id == trial.prn_id
    unm_err = (unmitigated_acq.detected_offset_samples - trial.code_offset + period // 2) % period - period // 2
    unm_acq_ok = bool(unm_prn_match and abs(unm_err) <= samples_per_chip // 2)

    original_interference_power = float(np.mean((trial.received[trial.truth_mask] - trial.clean[trial.truth_mask]) ** 2))
    residual_interference_power = float(np.mean((rec_result.reconstructed[trial.truth_mask] - trial.clean[trial.truth_mask]) ** 2))
    residual_ratio = residual_interference_power / max(original_interference_power, 1e-12)
    gap_match = gap_waveform_similarity(rec_result.reconstructed, trial.clean, trial.truth_mask)

    metrics = {
        "detection_probability": float(np.mean(mask[trial.truth_mask])),
        "false_alarm_rate": float(np.mean(mask[~trial.truth_mask])),
        "marked_ratio": float(np.mean(mask)),
        "event_detection_rate": event["event_detection_rate"],
        "false_event_count": event["false_event_count"],
        "blanked_sample_count": float(np.count_nonzero(mask)),
        "residual_interference_power_ratio": residual_ratio,
        "gap_waveform_match": gap_match,
        "estimated_amplitude": rec_result.estimated_amplitude,
        "post_corr_snr_db": reconstructed_acq.post_corr_snr_db,
        "unmitigated_post_corr_snr_db": unmitigated_acq.post_corr_snr_db,
        "snr_recovery_db": reconstructed_acq.post_corr_snr_db - unmitigated_acq.post_corr_snr_db,
        "effective_cn0_dbhz": reconstructed_acq.effective_cn0_dbhz,
        "acquisition_success": float(acquisition_success),
        "peak_to_next_ratio": reconstructed_acq.peak_to_next_ratio,
        "code_phase_error_chips": code_error_chips,
    }
    recovery = {
        "truth": {
            "prn_id": trial.prn_id,
            "code_offset": trial.code_offset,
            "doppler_hz": trial.doppler_hz,
            "data_bit": trial.data_bit,
        },
        "detected": {
            "prn_id": recovered_acq.detected_prn_id,
            "code_offset": recovered_acq.detected_offset_samples,
            "doppler_hz": recovered_acq.detected_doppler_hz,
            "data_bit": recovered_acq.detected_data_bit,
            "prompt_value": recovered_acq.prompt_value,
            "estimated_amplitude": rec_result.estimated_amplitude,
            "code_error_chips": code_error_chips,
            "doppler_error_hz": doppler_error_hz,
            "prn_match": prn_match,
            "bit_match": bit_match,
            "acquisition_success": acquisition_success,
        },
        "lags_chips": recovered_acq.lags_chips.tolist(),
        "blanked_corr": reconstructed_acq.correlation_profile.tolist(),
        "unmitigated_corr": unmitigated_acq.correlation_profile.tolist(),
        "oracle_corr": oracle_acq.correlation_profile.tolist(),
        "prn_scan": [
            {"prn_id": int(pid), "score": float(score)}
            for pid, score in sorted(recovered_acq.prn_scan_scores.items())
        ],
        "doppler_scan": {
            "frequencies_hz": recovered_acq.doppler_frequencies_hz.tolist(),
            "scores": recovered_acq.doppler_scan_scores.tolist(),
        },
        "early_prompt_late_error_chips": recovered_acq.early_prompt_late_error_chips,
        "unmitigated": {
            "prn_id": unmitigated_acq.detected_prn_id,
            "post_corr_snr_db": unmitigated_acq.post_corr_snr_db,
            "effective_cn0_dbhz": unmitigated_acq.effective_cn0_dbhz,
            "acquisition_success": unm_acq_ok,
            "peak_to_next_ratio": unmitigated_acq.peak_to_next_ratio,
            "code_phase_error_chips": float(unm_err / samples_per_chip),
        },
        "oracle": {
            "post_corr_snr_db": oracle_acq.post_corr_snr_db,
            "effective_cn0_dbhz": oracle_acq.effective_cn0_dbhz,
            "peak_to_next_ratio": oracle_acq.peak_to_next_ratio,
        },
    }
    return metrics, recovery, rec_result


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
    navic_rng = np.random.default_rng(int(seed) ^ 0x5A5A5A)
    prn_id = int(navic_rng.integers(1, 5))
    samples_per_chip = int(round(config.sample_rate / config.chip_rate))
    period = config.code_length * samples_per_chip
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
    if detector == "amplitude":
        mask, score = amplitude_detector(trial.received, guard=guard)
        threshold_value = float(_robust_threshold(score, 5.0))
        score_label = "Amplitude envelope"
    elif detector in {"db2", "db4"}:
        mask, score = wavelet_detector(trial.received, detector, level=3, threshold_scale=threshold_scale, guard=guard)
        threshold_value = float(_robust_threshold(score, threshold_scale))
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
        threshold_value = float(checkpoint["threshold"])
        score_label = "Learned Haar + db4 probability"

    metrics, recovery, rec_result = detection_and_blind_recovery(mask, trial, config)
    blanked = apply_blanking(trial.received, mask)
    stride = max(1, samples // 1800)
    indices = np.arange(0, samples, stride)

    if trial.truth_events:
        ev_start, ev_end = trial.truth_events[0]
        zoom_start = max(0, ev_start - 35)
        zoom_end = min(samples, ev_end + 35)
    else:
        zoom_start, zoom_end = 0, min(samples, 160)
    zoom_idx = np.arange(zoom_start, zoom_end)

    return {
        "sample_rate": config.sample_rate,
        "score_label": score_label,
        "threshold": threshold_value,
        "detector": detector,
        "metrics": metrics,
        "recovery": recovery,
        "events": [[int(start), int(end)] for start, end in trial.truth_events],
        "samples": {
            "index": indices.tolist(),
            "input": trial.received[indices].tolist(),
            "blanked": blanked[indices].tolist(),
            "reconstructed": rec_result.reconstructed[indices].tolist(),
            "estimated_navic": rec_result.estimated_navic[indices].tolist(),
            "clean": trial.clean[indices].tolist(),
            "truth": trial.truth_mask[indices].astype(int).tolist(),
            "mask": mask[indices].astype(int).tolist(),
            "score": score[indices].tolist(),
        },
        "pulse_zoom": {
            "index": zoom_idx.tolist(),
            "input": trial.received[zoom_idx].tolist(),
            "blanked": blanked[zoom_idx].tolist(),
            "reconstructed": rec_result.reconstructed[zoom_idx].tolist(),
            "estimated_navic": rec_result.estimated_navic[zoom_idx].tolist(),
            "clean": trial.clean[zoom_idx].tolist(),
            "truth": trial.truth_mask[zoom_idx].astype(int).tolist(),
            "mask": mask[zoom_idx].astype(int).tolist(),
            "score": score[zoom_idx].tolist(),
        },
    }
