"""Wavelet features and detection metrics."""

from __future__ import annotations

import numpy as np
import pywt


def _robust_scale(values: np.ndarray) -> np.ndarray:
    median = np.median(values)
    deviation = np.median(np.abs(values - median)) + 1e-6
    return (values - median) / (1.4826 * deviation)


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values
    kernel = np.ones(window, dtype=np.float64) / window
    padded = np.pad(values, (window // 2, window - 1 - window // 2), mode="reflect")
    return np.convolve(padded, kernel, mode="valid")


def make_wavelet_features(
    signal: np.ndarray,
    wavelet: str = "db4",
    level: int = 3,
    pair_spacing: int = 49,
    pulse_width: int = 14,
) -> np.ndarray:
    """Create normalized envelope, multiscale energy, and pair-support features."""
    centered = np.asarray(signal, dtype=np.float64) - np.median(signal)
    padding = (-centered.size) % (2**level)
    if padding:
        centered = np.pad(centered, (0, padding), mode="reflect")
    coefficients = pywt.wavedec(centered, wavelet, level=level, mode="symmetric")
    details = []
    for detail_level in range(1, level + 1):
        detail_only = [np.zeros_like(component) for component in coefficients]
        detail_only[-detail_level] = coefficients[-detail_level]
        details.append(pywt.waverec(detail_only, wavelet, mode="symmetric")[:centered.size])
    energies = [np.log1p(detail**2) for detail in details]
    maximum_energy = np.max(np.vstack(energies), axis=0)
    pair_support = np.zeros_like(maximum_energy)
    for spacing in range(max(1, pair_spacing - 3), min(maximum_energy.size, pair_spacing + 4)):
        shifted = np.zeros_like(maximum_energy)
        shifted[spacing:] = np.minimum(maximum_energy[spacing:], maximum_energy[:-spacing])
        pair_support = np.maximum(pair_support, shifted)
    columns = [_robust_scale(np.abs(centered))]
    columns.extend(_robust_scale(energy) for energy in energies)
    columns.append(_robust_scale(_smooth(maximum_energy, 7)))
    columns.append(_robust_scale(pair_support))
    return np.column_stack(columns)[: signal.size].astype(np.float32)


def make_wavelet_feature_bank(
    signal: np.ndarray,
    wavelets: list[str],
    level: int,
    pair_spacing: int,
    pulse_width: int,
    sample_rate: float = 4.092e6,
    if_frequency: float = 250e3,
) -> np.ndarray:
    """Concatenate DWT features with a DME pulse matched-feature pair."""
    feature_sets = [
        make_wavelet_features(signal, wavelet, level, pair_spacing, pulse_width)
        for wavelet in wavelets
    ]
    centered = np.asarray(signal, dtype=np.float64) - np.median(signal)
    width = max(2, int(pulse_width))
    time = np.arange(width, dtype=np.float64)
    envelope = np.exp(-0.5 * ((time - (width - 1) / 2) / max(width / 6, 1.0)) ** 2)
    phase_time = 2 * np.pi * if_frequency * np.arange(width) / sample_rate
    in_phase = envelope * np.cos(phase_time)
    quadrature = envelope * np.sin(phase_time)
    in_phase -= np.mean(in_phase)
    quadrature -= np.mean(quadrature)
    in_phase /= np.linalg.norm(in_phase) + 1e-12
    quadrature /= np.linalg.norm(quadrature) + 1e-12
    correlation_i = np.convolve(centered, in_phase[::-1], mode="same")
    correlation_q = np.convolve(centered, quadrature[::-1], mode="same")
    matched = np.hypot(correlation_i, correlation_q)
    pair_support = np.zeros_like(matched)
    for spacing in range(max(1, pair_spacing - 3), pair_spacing + 4):
        shifted = np.zeros_like(matched)
        shifted[spacing:] = np.minimum(matched[spacing:], matched[:-spacing])
        pair_support = np.maximum(pair_support, shifted)
    feature_sets.append(np.column_stack([
        _robust_scale(matched),
        _robust_scale(pair_support),
    ]).astype(np.float32))
    return np.column_stack(feature_sets)


def expand_mask(mask: np.ndarray, guard: int) -> np.ndarray:
    """Expand detected runs by a configurable number of samples."""
    if guard <= 0:
        return mask.astype(bool, copy=True)
    kernel = np.ones(2 * guard + 1, dtype=np.int8)
    return np.convolve(mask.astype(np.int8), kernel, mode="same") > 0


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def event_metrics(
    predicted: np.ndarray,
    truth: np.ndarray,
    truth_events: list[tuple[int, int]] | None = None,
    overlap: float = 0.5,
) -> dict[str, float]:
    """Measure complete DME-pair hits and false event runs."""
    truth_runs = truth_events if truth_events is not None else _runs(truth)
    predicted_runs = _runs(predicted)
    hits = 0
    for truth_start, truth_end in truth_runs:
        truth_region = truth[truth_start:truth_end]
        contaminated_count = max(int(np.count_nonzero(truth_region)), 1)
        detected_count = int(np.count_nonzero(predicted[truth_start:truth_end] & truth_region))
        if detected_count / contaminated_count >= overlap:
            hits += 1
    false_events = sum(
        not any(max(0, min(truth_end, end) - max(truth_start, start)) > 0 for truth_start, truth_end in truth_runs)
        for start, end in predicted_runs
    )
    return {
        "event_detection_rate": hits / max(len(truth_runs), 1),
        "false_event_count": float(false_events),
    }
