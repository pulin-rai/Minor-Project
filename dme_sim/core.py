"""Signal, interference, and classical detector primitives."""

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
    for start, end in _runs(candidate):
        left = max(0, start - guard)
        right = min(signal.size, end + guard)
        mask[left:right] = True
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
