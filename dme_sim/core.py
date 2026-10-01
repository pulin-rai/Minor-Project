"""Signal, interference, detector, and receiver primitives."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pywt


@dataclass(frozen=True)
class SimulationConfig:
    sample_rate: float = 4.092e6
    chip_rate: float = 1.023e6
    code_length: int = 1023
    samples: int = 8192
    if_frequency: float = 250e3
    dme_width: int = 14
    dme_spacing: int = 49
    dme_events: int = 3


@dataclass
class Trial:
    clean: np.ndarray
    received: np.ndarray
    truth_mask: np.ndarray
    truth_events: list[tuple[int, int]]
    code: np.ndarray


def make_code(config: SimulationConfig, rng: np.random.Generator) -> np.ndarray:
    return rng.choice(np.array([-1.0, 1.0]), size=config.code_length)


def generate_trial(
    config: SimulationConfig,
    rng: np.random.Generator,
    snr_db: float,
    dme_snr_db: float,
) -> Trial:
    code = make_code(config, rng)
    chips = np.resize(code, int(np.ceil(config.samples / (config.sample_rate / config.chip_rate))))
    spreading = np.repeat(chips, int(config.sample_rate / config.chip_rate))[: config.samples]
    time = np.arange(config.samples) / config.sample_rate
    clean = spreading * np.cos(2 * np.pi * config.if_frequency * time)
    signal_power = np.mean(clean**2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    received = clean + rng.normal(0.0, np.sqrt(noise_power), config.samples)

    truth_mask = np.zeros(config.samples, dtype=bool)
    truth_events: list[tuple[int, int]] = []
    dme_power = signal_power * 10 ** (dme_snr_db / 10)
    pulse_amplitude = np.sqrt(dme_power * 2.0)
    spacing = max(config.samples // (config.dme_events + 1), config.dme_spacing * 4)
    for event_index in range(config.dme_events):
        start = spacing * (event_index + 1) - config.dme_spacing // 2
        second = start + config.dme_spacing
        for pulse_start in (start, second):
            pulse_end = min(pulse_start + config.dme_width, config.samples)
            received[pulse_start:pulse_end] += pulse_amplitude
            truth_mask[pulse_start:pulse_end] = True
        truth_events.append((start, min(second + config.dme_width, config.samples)))
    return Trial(clean, received, truth_mask, truth_events, code)


def _robust_threshold(values: np.ndarray, scale: float = 6.0) -> float:
    median = np.median(values)
    deviation = np.median(np.abs(values - median)) + 1e-12
    return median + scale * 1.4826 * deviation


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def amplitude_detector(signal: np.ndarray, guard: int = 8) -> tuple[np.ndarray, np.ndarray]:
    envelope = np.abs(signal)
    candidate = envelope > _robust_threshold(envelope, 5.0)
    mask = np.zeros(signal.size, dtype=bool)
    events = []
    for start, end in _runs(candidate):
        left = max(0, start - guard)
        right = min(signal.size, end + guard)
        mask[left:right] = True
        events.append((left, right))
    return mask, envelope


def wavelet_detector(
    signal: np.ndarray,
    wavelet: str,
    level: int = 3,
    threshold_scale: float = 7.0,
    guard: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    centered = signal - np.median(signal)
    coefficients = pywt.swt(centered, wavelet, level=level, trim_approx=False)
    detail_energy = np.max(np.vstack([detail**2 for _, detail in coefficients]), axis=0)
    threshold = _robust_threshold(detail_energy, threshold_scale)
    candidate = detail_energy > threshold
    mask = np.zeros(signal.size, dtype=bool)
    for start, end in _runs(candidate):
        left = max(0, start - guard)
        right = min(signal.size, end + guard)
        mask[left:right] = True
    return mask, detail_energy


def apply_blank(signal: np.ndarray, mask: np.ndarray) -> np.ndarray:
    output = signal.copy()
    output[mask] = 0.0
    return output


def reconstruct_navic(
    signal: np.ndarray,
    mask: np.ndarray,
    code: np.ndarray,
    sample_rate: float,
    if_frequency: float,
) -> np.ndarray:
    """Replace contaminated samples with a fitted NavIC-like carrier model.

    The receiver is assumed to know the spreading code and approximate IF after
    acquisition. Coefficients are fitted only on retained samples, so DME does
    not influence the reconstruction model.
    """
    sample_count = signal.size
    chip_samples = max(1, round(sample_rate / 1.023e6))
    spreading = np.repeat(np.resize(code, int(np.ceil(sample_count / chip_samples))), chip_samples)[:sample_count]
    time = np.arange(sample_count) / sample_rate
    basis = np.column_stack((spreading * np.cos(2 * np.pi * if_frequency * time), spreading * np.sin(2 * np.pi * if_frequency * time)))
    retained = ~mask
    if np.count_nonzero(retained) < 4:
        return apply_blank(signal, mask)
    coefficients, _, _, _ = np.linalg.lstsq(basis[retained], signal[retained], rcond=None)
    estimate = basis @ coefficients
    output = signal.copy()
    output[mask] = estimate[mask]
    return output


def apply_soft_weight(signal: np.ndarray, score: np.ndarray, strength: float = 0.85) -> np.ndarray:
    """Attenuate high-score samples while retaining their NavIC contribution."""
    normalized = score / (np.percentile(score, 99.5) + 1e-12)
    weights = np.clip(1.0 - strength * normalized, 0.0, 1.0)
    return signal * weights


def interpolate_masked(signal: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Linearly interpolate across masked samples as a simple baseline."""
    output = signal.copy()
    indices = np.arange(signal.size)
    retained = ~mask
    if np.count_nonzero(retained) < 2:
        return output
    output[mask] = np.interp(indices[mask], indices[retained], signal[retained])
    return output


def wavelet_shrink(signal: np.ndarray, wavelet: str, level: int = 3) -> np.ndarray:
    """Denoise impulsive detail energy with universal wavelet shrinkage."""
    coefficients = pywt.wavedec(signal, wavelet, level=level, mode="periodization")
    detail = coefficients[-1]
    sigma = np.median(np.abs(detail - np.median(detail))) / 0.6745 + 1e-12
    threshold = sigma * np.sqrt(2 * np.log(signal.size))
    filtered = [coefficients[0]] + [pywt.threshold(detail, threshold, mode="soft") for detail in coefficients[1:]]
    return pywt.waverec(filtered, wavelet, mode="periodization")[: signal.size]


def acquire(signal: np.ndarray, clean_reference: np.ndarray, threshold: float = 0.12) -> tuple[bool, int, float]:
    correlation = np.abs(np.fft.ifft(np.fft.fft(signal) * np.conj(np.fft.fft(clean_reference))))
    peak_index = int(np.argmax(correlation))
    peak = float(correlation[peak_index] / (np.linalg.norm(signal) * np.linalg.norm(clean_reference) + 1e-12))
    return peak >= threshold, peak_index, peak


def receiver_metrics(clean: np.ndarray, mitigated: np.ndarray, truth_mask: np.ndarray) -> dict[str, float]:
    retained = ~truth_mask
    residual = mitigated[retained] - clean[retained]
    signal_power = np.mean(clean[retained] ** 2)
    noise_power = np.mean(residual**2) + 1e-12
    return {"cn0_proxy_db": float(10 * np.log10(signal_power / noise_power)), "signal_preservation_ratio": float(np.mean(mitigated != 0.0))}
