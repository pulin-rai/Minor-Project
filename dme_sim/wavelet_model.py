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
    coefficients = pywt.swt(centered, wavelet, level=level, trim_approx=False)
    energies = [np.log1p(detail**2) for _, detail in coefficients]
    maximum_energy = np.max(np.vstack(energies), axis=0)
    pair_support = np.zeros_like(maximum_energy)
    if 0 < pair_spacing < maximum_energy.size:
        pair_support[pair_spacing:] = np.minimum(maximum_energy[pair_spacing:], maximum_energy[:-pair_spacing])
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
) -> np.ndarray:
    """Concatenate complementary wavelet-family features."""
    return np.column_stack([
        make_wavelet_features(signal, wavelet, level, pair_spacing, pulse_width)
        for wavelet in wavelets
    ])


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
