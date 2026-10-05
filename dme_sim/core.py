"""Signal, interference, and classical detector primitives."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pywt

from .dme import DMEConfig, generate_dme_interference


@dataclass(frozen=True)
class SimulationConfig:
    sample_rate: float = 4.092e6
    chip_rate: float = 1.023e6
    code_length: int = 1023
    samples: int = 8192
    # Real-valued equivalent baseband: NavIC L5 is centered at DC and the
    # DME reply channel at 1176.0 MHz is offset by 450 kHz from L5 (1176.45 MHz).
    if_frequency: float = 0.0
    navic_l5_rf_frequency: float = 1176.45e6
    dme_rf_frequency: float = 1176.0e6
    dme_width: int = 14
    dme_spacing: int = 49
    dme_events: int | None = None

    @property
    def dme_if_frequency(self) -> float:
        """Absolute real-sampled IF representing the DME/L5 RF offset."""
        return abs(self.if_frequency + self.dme_rf_frequency - self.navic_l5_rf_frequency)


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

    dme_waveform, truth_mask, truth_events = generate_dme_interference(
        samples=config.samples,
        sample_rate=config.sample_rate,
        signal_power=signal_power,
        dme_snr_db=dme_snr_db,
        config=DMEConfig(
            pulse_width=config.dme_width,
            pair_spacing=config.dme_spacing,
            events=config.dme_events,
            min_events=1,
            max_events=12,
            carrier_frequency=config.dme_if_frequency,
            mean_event_rate_hz=2000.0,
            max_event_rate_hz=2850.0,
        ),
        phase=float(rng.uniform(0, 2 * np.pi)),
        rng=rng,
    )
    received += dme_waveform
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
    padding = (-centered.size) % (2**level)
    padded = np.pad(centered, (0, padding), mode="reflect") if padding else centered
    coefficients = pywt.wavedec(padded, wavelet, level=level, mode="symmetric")
    detail_components = []
    for detail_level in range(1, level + 1):
        detail_only = [np.zeros_like(component) for component in coefficients]
        detail_only[-detail_level] = coefficients[-detail_level]
        detail_components.append(pywt.waverec(detail_only, wavelet, mode="symmetric")[:padded.size])
    detail_energy = np.max(np.vstack([detail**2 for detail in detail_components]), axis=0)[:signal.size]
    threshold = _robust_threshold(detail_energy, threshold_scale)
    candidate = detail_energy > threshold
    mask = np.zeros(signal.size, dtype=bool)
    for start, end in _runs(candidate):
        left = max(0, start - guard)
        right = min(signal.size, end + guard)
        mask[left:right] = True
    return mask, detail_energy


def apply_blanking(signal: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Replace detected interference samples with zero before receiver processing."""
    if signal.shape != mask.shape:
        raise ValueError("signal and blanking mask must have the same shape")
    blanked = np.asarray(signal).copy()
    blanked[mask.astype(bool)] = 0
    return blanked
