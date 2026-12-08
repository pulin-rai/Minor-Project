"""Signal, interference, and classical detector primitives."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pywt

from .dme import DMEConfig, generate_dme_interference

# Standard 10-bit Gold code G2 phase-selector tap pairs (1-indexed) for PRN IDs 1..32.
_GOLD_TAPS: dict[int, tuple[int, int]] = {
    1: (2, 6), 2: (3, 7), 3: (4, 8), 4: (5, 9), 5: (1, 9), 6: (2, 10), 7: (1, 8), 8: (2, 9),
    9: (3, 10), 10: (2, 3), 11: (3, 4), 12: (5, 6), 13: (6, 7), 14: (7, 8), 15: (8, 9), 16: (9, 10),
    17: (1, 4), 18: (2, 5), 19: (3, 6), 20: (4, 7), 21: (5, 8), 22: (6, 9), 23: (1, 3), 24: (4, 6),
    25: (5, 7), 26: (6, 8), 27: (7, 9), 28: (8, 10), 29: (1, 6), 30: (2, 7), 31: (3, 8), 32: (4, 9),
}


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
    prn_id: int = 1
    code_offset: int = 0
    doppler_hz: float = 0.0
    data_bit: int = 1


def make_code(config: SimulationConfig, rng: np.random.Generator) -> np.ndarray:
    return rng.choice(np.array([-1.0, 1.0]), size=config.code_length)


def gold_code(prn_id: int = 1, code_length: int = 1023) -> np.ndarray:
    """Generate a deterministic standard 1023-chip Gold code (+1 / -1) for a PRN ID."""
    if code_length != 1023 or prn_id not in _GOLD_TAPS:
        rng = np.random.default_rng(10000 + prn_id)
        return rng.choice(np.array([-1.0, 1.0]), size=code_length)
    tap_a, tap_b = _GOLD_TAPS[prn_id]
    g1 = np.ones(10, dtype=np.int8)
    g2 = np.ones(10, dtype=np.int8)
    chips = np.empty(1023, dtype=np.float64)
    for idx in range(1023):
        out_g1 = g1[9]
        out_g2 = g2[tap_a - 1] ^ g2[tap_b - 1]
        chips[idx] = -1.0 if (out_g1 ^ out_g2) else 1.0
        fb1 = g1[2] ^ g1[9]
        fb2 = g2[1] ^ g2[2] ^ g2[5] ^ g2[7] ^ g2[8] ^ g2[9]
        g1[1:] = g1[:-1]
        g1[0] = fb1
        g2[1:] = g2[:-1]
        g2[0] = fb2
    return chips


def generate_trial(
    config: SimulationConfig,
    rng: np.random.Generator,
    snr_db: float,
    dme_snr_db: float,
    prn_id: int | None = None,
    code_offset: int = 0,
    doppler_hz: float = 0.0,
    data_bit: int = 1,
    use_gold_code: bool = False,
) -> Trial:
    resolved_prn = int(prn_id) if prn_id is not None else 1
    if use_gold_code or prn_id is not None:
        code = gold_code(resolved_prn, config.code_length)
    else:
        code = make_code(config, rng)

    samples_per_chip = int(round(config.sample_rate / config.chip_rate))
    replica = np.repeat(code, samples_per_chip)
    shifted_replica = np.roll(replica, code_offset % replica.size)
    spreading = np.resize(shifted_replica, config.samples).astype(np.float64)

    time = np.arange(config.samples) / config.sample_rate
    carrier_freq = config.if_frequency + doppler_hz
    clean = float(data_bit) * spreading * np.cos(2 * np.pi * carrier_freq * time)
    signal_power = float(np.mean(clean**2))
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
    return Trial(
        clean=clean,
        received=received,
        truth_mask=truth_mask,
        truth_events=truth_events,
        code=code,
        prn_id=resolved_prn,
        code_offset=code_offset % replica.size,
        doppler_hz=float(doppler_hz),
        data_bit=int(1 if data_bit >= 0 else -1),
    )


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
