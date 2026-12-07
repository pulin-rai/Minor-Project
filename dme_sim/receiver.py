"""Post-blanking NavIC PRN acquisition, correlation-SNR, and signal recovery."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import apply_blanking


@dataclass(frozen=True)
class AcquisitionResult:
    """Metrics and zoomed correlation profile from PRN code acquisition."""

    detected_offset_samples: int
    code_phase_error_samples: int
    code_phase_error_chips: float
    acquisition_success: bool
    post_corr_snr_db: float
    effective_cn0_dbhz: float
    peak_to_next_ratio: float
    prompt_amplitude_ratio: float
    early_prompt_late_error_chips: float
    correlation_lags_chips: np.ndarray
    correlation_profile: np.ndarray


def make_prn_replica(code: np.ndarray, sample_rate: float, chip_rate: float) -> tuple[np.ndarray, int]:
    """Expand a chip-rate PRN code to the digitized IF sample rate."""
    if sample_rate <= 0 or chip_rate <= 0:
        raise ValueError("sample_rate and chip_rate must be positive")
    samples_per_chip = int(round(sample_rate / chip_rate))
    if samples_per_chip <= 0:
        raise ValueError("sample_rate must be at least chip_rate")
    replica = np.repeat(np.asarray(code, dtype=np.float64), samples_per_chip)
    return replica, samples_per_chip


def correlate_prn(
    signal: np.ndarray,
    code: np.ndarray,
    sample_rate: float,
    chip_rate: float,
    if_frequency: float = 0.0,
) -> tuple[np.ndarray, int, int]:
    """Compute coherent circular PRN correlation across all sample lags."""
    signal_arr = np.asarray(signal, dtype=np.float64)
    replica, samples_per_chip = make_prn_replica(code, sample_rate, chip_rate)
    period = replica.size

    if signal_arr.size >= period:
        periods = signal_arr.size // period
        usable = periods * period
        segment = signal_arr[:usable]
        if if_frequency != 0.0:
            time = np.arange(usable, dtype=np.float64) / sample_rate
            segment = segment * np.cos(2.0 * np.pi * if_frequency * time)
        summed = segment.reshape(periods, period).sum(axis=0)
        local = replica
    else:
        usable = signal_arr.size
        segment = signal_arr
        if if_frequency != 0.0:
            time = np.arange(usable, dtype=np.float64) / sample_rate
            segment = segment * np.cos(2.0 * np.pi * if_frequency * time)
        summed = np.zeros(period, dtype=np.float64)
        summed[:usable] = segment
        local = replica

    correlation = np.fft.irfft(
        np.fft.rfft(summed) * np.conj(np.fft.rfft(local)),
        n=local.size,
    )
    return correlation, usable, samples_per_chip


def despread_prompt(
    signal: np.ndarray,
    code: np.ndarray,
    sample_rate: float,
    chip_rate: float,
    if_frequency: float = 0.0,
    offset: int = 0,
) -> np.ndarray:
    """Despread full 1-ms code periods at the acquired sample offset."""
    signal_arr = np.asarray(signal, dtype=np.float64)
    replica, _ = make_prn_replica(code, sample_rate, chip_rate)
    period = replica.size
    shifted_code = np.roll(replica, offset % period)

    if signal_arr.size >= period:
        periods = signal_arr.size // period
        usable = periods * period
        segment = signal_arr[:usable]
        if if_frequency != 0.0:
            time = np.arange(usable, dtype=np.float64) / sample_rate
            segment = segment * np.cos(2.0 * np.pi * if_frequency * time)
        blocks = segment.reshape(periods, period)
        return (blocks @ shifted_code) / period

    usable = signal_arr.size
    segment = signal_arr
    if if_frequency != 0.0:
        time = np.arange(usable, dtype=np.float64) / sample_rate
        segment = segment * np.cos(2.0 * np.pi * if_frequency * time)
    local = np.resize(shifted_code, usable)
    return np.array([float(np.dot(segment, local) / usable)], dtype=np.float64)


def acquire_navic_signal(
    signal: np.ndarray,
    clean: np.ndarray,
    code: np.ndarray,
    sample_rate: float,
    chip_rate: float,
    if_frequency: float = 0.0,
    true_offset: int = 0,
    half_window_chips: int = 6,
) -> AcquisitionResult:
    """Acquire NavIC PRN code phase and measure post-correlation SNR and C/N0."""
    correlation, usable, samples_per_chip = correlate_prn(
        signal, code, sample_rate, chip_rate, if_frequency
    )
    clean_corr, _, _ = correlate_prn(clean, code, sample_rate, chip_rate, if_frequency)
    corr_len = correlation.size
    magnitude = np.abs(correlation)
    peak_idx = int(np.argmax(magnitude))

    indices = np.arange(corr_len)
    peak_distance = np.minimum(np.abs(indices - peak_idx), corr_len - np.abs(indices - peak_idx))
    noise_bins = magnitude[peak_distance > samples_per_chip]
    noise_power = float(np.mean(noise_bins**2)) if noise_bins.size else 1e-12
    peak_power = float(magnitude[peak_idx] ** 2)
    snr_linear = peak_power / max(noise_power, 1e-12)
    post_corr_snr_db = float(10.0 * np.log10(max(snr_linear, 1e-12)))

    coherent_time = usable / sample_rate
    # Account for ~0.5 average cos^2 carrier-wipeoff gain when IF != 0.
    carrier_factor = 1.0 if if_frequency == 0.0 else 0.5
    effective_cn0_dbhz = float(10.0 * np.log10(max(snr_linear / (2.0 * coherent_time * carrier_factor), 1e-12)))

    true_idx = true_offset % corr_len
    raw_error = (peak_idx - true_idx + corr_len // 2) % corr_len - corr_len // 2
    code_phase_error_samples = int(raw_error)
    code_phase_error_chips = float(code_phase_error_samples / samples_per_chip)
    acquisition_success = abs(code_phase_error_samples) <= samples_per_chip // 2

    max_sidelobe = float(np.max(noise_bins)) if noise_bins.size else 1e-12
    peak_to_next_ratio = float(magnitude[peak_idx] / max(max_sidelobe, 1e-12))

    clean_prompt = float(np.abs(clean_corr[true_idx]))
    prompt_amplitude_ratio = float(np.abs(correlation[true_idx]) / max(clean_prompt, 1e-12))

    half_chip = max(1, samples_per_chip // 2)
    early_mag = float(magnitude[(peak_idx - half_chip) % corr_len])
    late_mag = float(magnitude[(peak_idx + half_chip) % corr_len])
    epl_error_chips = float((early_mag - late_mag) / max(2.0 * (early_mag + late_mag), 1e-12))

    half_window_samples = min(half_window_chips * samples_per_chip, corr_len // 2)
    lag_offsets = np.arange(-half_window_samples, half_window_samples + 1, dtype=int)
    profile = magnitude[(true_idx + lag_offsets) % corr_len] / max(clean_prompt, 1e-12)

    return AcquisitionResult(
        detected_offset_samples=peak_idx,
        code_phase_error_samples=code_phase_error_samples,
        code_phase_error_chips=code_phase_error_chips,
        acquisition_success=acquisition_success,
        post_corr_snr_db=post_corr_snr_db,
        effective_cn0_dbhz=effective_cn0_dbhz,
        peak_to_next_ratio=peak_to_next_ratio,
        prompt_amplitude_ratio=prompt_amplitude_ratio,
        early_prompt_late_error_chips=epl_error_chips,
        correlation_lags_chips=lag_offsets / samples_per_chip,
        correlation_profile=profile,
    )


def recover_navic_signal(
    received: np.ndarray,
    mask: np.ndarray,
    clean: np.ndarray,
    code: np.ndarray,
    sample_rate: float,
    chip_rate: float,
    if_frequency: float = 0.0,
) -> tuple[np.ndarray, AcquisitionResult, AcquisitionResult]:
    """Blank detected DME samples and acquire the NavIC PRN signal."""
    blanked = apply_blanking(received, mask)
    recovered_acq = acquire_navic_signal(
        blanked, clean, code, sample_rate, chip_rate, if_frequency
    )
    unmitigated_acq = acquire_navic_signal(
        received, clean, code, sample_rate, chip_rate, if_frequency
    )
    return blanked, recovered_acq, unmitigated_acq

