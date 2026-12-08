"""Post-blanking NavIC PRN acquisition, blind 2D search, and signal recovery."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import apply_blanking


@dataclass(frozen=True)
class AcquisitionResult:
    """Metrics and zoomed correlation profile from single-PRN code acquisition."""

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


@dataclass(frozen=True)
class BlindAcquisitionResult:
    """Blind 2D (PRN x Doppler x Code Phase) acquisition result without clean reference."""

    detected_prn_id: int
    detected_offset_samples: int
    detected_doppler_hz: float
    detected_data_bit: int
    prompt_value: float
    post_corr_snr_db: float
    effective_cn0_dbhz: float
    peak_to_next_ratio: float
    early_prompt_late_error_chips: float
    lags_chips: np.ndarray
    correlation_profile: np.ndarray
    prn_scan_scores: dict[int, float]
    doppler_frequencies_hz: np.ndarray
    doppler_scan_scores: np.ndarray


@dataclass(frozen=True)
class ReconstructionResult:
    """In-place NavIC waveform reconstruction replacing blanked DME samples."""

    reconstructed: np.ndarray
    estimated_navic: np.ndarray
    estimated_amplitude: float
    acquisition: BlindAcquisitionResult


def make_prn_replica(code: np.ndarray, sample_rate: float, chip_rate: float) -> tuple[np.ndarray, int]:
    """Expand a chip-rate PRN code to the digitized IF sample rate."""
    if sample_rate <= 0 or chip_rate <= 0:
        raise ValueError("sample_rate and chip_rate must be positive")
    samples_per_chip = int(round(sample_rate / chip_rate))
    if samples_per_chip <= 0:
        raise ValueError("sample_rate must be at least chip_rate")
    replica = np.repeat(np.asarray(code, dtype=np.float64), samples_per_chip)
    return replica, samples_per_chip


def _prepare_wiped_blocks(
    signal: np.ndarray,
    period: int,
    sample_rate: float,
    carrier_hz: float,
) -> tuple[np.ndarray, int]:
    signal_arr = np.asarray(signal, dtype=np.float64)
    if signal_arr.size >= period:
        periods = signal_arr.size // period
        usable = periods * period
        segment = signal_arr[:usable]
        if carrier_hz != 0.0:
            time = np.arange(usable, dtype=np.float64) / sample_rate
            wiped = segment * np.exp(-1j * 2.0 * np.pi * carrier_hz * time)
        else:
            wiped = segment.astype(np.complex128)
        summed = wiped.reshape(periods, period).sum(axis=0)
        return summed, usable

    usable = signal_arr.size
    if carrier_hz != 0.0:
        time = np.arange(usable, dtype=np.float64) / sample_rate
        wiped = signal_arr * np.exp(-1j * 2.0 * np.pi * carrier_hz * time)
    else:
        wiped = signal_arr.astype(np.complex128)
    summed = np.zeros(period, dtype=np.complex128)
    summed[:usable] = wiped
    return summed, usable


def correlate_prn(
    signal: np.ndarray,
    code: np.ndarray,
    sample_rate: float,
    chip_rate: float,
    if_frequency: float = 0.0,
    doppler_hz: float = 0.0,
) -> tuple[np.ndarray, int, int]:
    """Compute coherent complex circular PRN correlation across all sample lags."""
    replica, samples_per_chip = make_prn_replica(code, sample_rate, chip_rate)
    period = replica.size
    summed, usable = _prepare_wiped_blocks(signal, period, sample_rate, if_frequency + doppler_hz)
    correlation = np.fft.ifft(np.fft.fft(summed) * np.conj(np.fft.fft(replica)))
    if if_frequency + doppler_hz == 0.0:
        correlation = correlation.real
    return correlation, usable, samples_per_chip


def despread_prompt(
    signal: np.ndarray,
    code: np.ndarray,
    sample_rate: float,
    chip_rate: float,
    if_frequency: float = 0.0,
    offset: int = 0,
    doppler_hz: float = 0.0,
) -> np.ndarray:
    """Despread 1-ms code periods at the acquired sample offset and carrier frequency."""
    signal_arr = np.asarray(signal, dtype=np.float64)
    replica, _ = make_prn_replica(code, sample_rate, chip_rate)
    period = replica.size
    shifted_code = np.roll(replica, offset % period)
    carrier_hz = if_frequency + doppler_hz
    scale = 1.0 if carrier_hz == 0.0 else 2.0

    if signal_arr.size >= period:
        periods = signal_arr.size // period
        usable = periods * period
        segment = signal_arr[:usable]
        if carrier_hz != 0.0:
            time = np.arange(usable, dtype=np.float64) / sample_rate
            wiped = segment * np.exp(-1j * 2.0 * np.pi * carrier_hz * time)
        else:
            wiped = segment.astype(np.complex128)
        blocks = wiped.reshape(periods, period)
        return ((blocks @ shifted_code).real * scale) / period

    usable = signal_arr.size
    if carrier_hz != 0.0:
        time = np.arange(usable, dtype=np.float64) / sample_rate
        wiped = signal_arr * np.exp(-1j * 2.0 * np.pi * carrier_hz * time)
    else:
        wiped = signal_arr.astype(np.complex128)
    local = np.resize(shifted_code, usable)
    return np.array([float(np.dot(wiped, local).real * scale / usable)], dtype=np.float64)


def _score_correlation(
    correlation: np.ndarray,
    samples_per_chip: int,
    usable: int,
    sample_rate: float,
    carrier_hz: float,
) -> tuple[int, float, float, float, float, np.ndarray]:
    corr_len = correlation.size
    magnitude = np.abs(correlation)
    peak_idx = int(np.argmax(magnitude))

    indices = np.arange(corr_len)
    peak_distance = np.minimum(np.abs(indices - peak_idx), corr_len - np.abs(indices - peak_idx))
    noise_bins = magnitude[peak_distance > samples_per_chip]
    noise_power = float(np.mean(noise_bins**2)) if noise_bins.size else 1e-12
    noise_rms = float(np.sqrt(max(noise_power, 1e-12)))
    peak_power = float(magnitude[peak_idx] ** 2)
    snr_linear = peak_power / max(noise_power, 1e-12)
    post_corr_snr_db = float(10.0 * np.log10(max(snr_linear, 1e-12)))

    coherent_time = usable / sample_rate
    carrier_factor = 1.0 if carrier_hz == 0.0 else 0.5
    effective_cn0_dbhz = float(10.0 * np.log10(max(snr_linear / (2.0 * coherent_time * carrier_factor), 1e-12)))

    max_sidelobe = float(np.max(noise_bins)) if noise_bins.size else 1e-12
    peak_to_next_ratio = float(magnitude[peak_idx] / max(max_sidelobe, 1e-12))

    half_chip = max(1, samples_per_chip // 2)
    early_mag = float(magnitude[(peak_idx - half_chip) % corr_len])
    late_mag = float(magnitude[(peak_idx + half_chip) % corr_len])
    epl_error_chips = float((early_mag - late_mag) / max(2.0 * (early_mag + late_mag), 1e-12))

    return peak_idx, post_corr_snr_db, effective_cn0_dbhz, peak_to_next_ratio, epl_error_chips, magnitude / noise_rms


def blind_acquire_navic(
    signal: np.ndarray,
    prn_codes: dict[int, np.ndarray],
    sample_rate: float,
    chip_rate: float,
    if_frequency: float = 0.0,
    doppler_grid_hz: np.ndarray | None = None,
    half_window_chips: int = 6,
    center_offset: int | None = None,
) -> BlindAcquisitionResult:
    """Blindly search PRN IDs, Doppler bins, and code phases without a clean signal."""
    if not prn_codes:
        raise ValueError("prn_codes must not be empty")
    if doppler_grid_hz is None:
        if if_frequency == 0.0:
            doppler_grid_hz = np.arange(0.0, 5001.0, 250.0)
        else:
            doppler_grid_hz = np.arange(-5000.0, 5001.0, 250.0)

    replicas: dict[int, np.ndarray] = {}
    replica_ffts: dict[int, np.ndarray] = {}
    samples_per_chip = 1
    period = 1
    for prn_id, code in prn_codes.items():
        replica, spc = make_prn_replica(code, sample_rate, chip_rate)
        replicas[prn_id] = replica
        replica_ffts[prn_id] = np.conj(np.fft.fft(replica))
        samples_per_chip = spc
        period = replica.size

    wiped_ffts: list[np.ndarray] = []
    usable = 0
    for doppler_hz in doppler_grid_hz:
        summed, usable = _prepare_wiped_blocks(signal, period, sample_rate, if_frequency + float(doppler_hz))
        wiped_ffts.append(np.fft.fft(summed))

    best_score = -1.0
    best_prn = next(iter(prn_codes))
    best_doppler = float(doppler_grid_hz[0])
    best_corr = np.zeros(period, dtype=np.complex128)
    prn_scan_scores: dict[int, float] = {}
    prn_doppler_curves: dict[int, np.ndarray] = {}

    for prn_id, rep_fft in replica_ffts.items():
        best_prn_score = -1.0
        doppler_scores = np.empty(len(doppler_grid_hz), dtype=np.float64)
        for d_idx, (doppler_hz, w_fft) in enumerate(zip(doppler_grid_hz, wiped_ffts)):
            corr = np.fft.ifft(w_fft * rep_fft)
            mag = np.abs(corr)
            peak_idx = int(np.argmax(mag))
            indices = np.arange(period)
            dist = np.minimum(np.abs(indices - peak_idx), period - np.abs(indices - peak_idx))
            noise_bins = mag[dist > samples_per_chip]
            noise_rms = float(np.sqrt(max(float(np.mean(noise_bins**2)), 1e-12)))
            score = float(mag[peak_idx] / noise_rms)
            doppler_scores[d_idx] = score
            if score > best_prn_score:
                best_prn_score = score
            if score > best_score:
                best_score = score
                best_prn = prn_id
                best_doppler = float(doppler_hz)
                best_corr = corr
        prn_scan_scores[prn_id] = best_prn_score
        prn_doppler_curves[prn_id] = doppler_scores

    coarse_peak_idx = int(np.argmax(np.abs(best_corr)))
    fine_step = 25.0
    fine_min = max(0.0, best_doppler - 200.0) if if_frequency == 0.0 else best_doppler - 200.0
    fine_grid = np.arange(fine_min, best_doppler + 201.0, fine_step)
    shifted_best = np.roll(replicas[best_prn], coarse_peak_idx)
    signal_arr = np.asarray(signal, dtype=np.float64)
    if signal_arr.size >= period:
        seg = signal_arr[: (signal_arr.size // period) * period]
        local_rep = np.resize(shifted_best, seg.size)
    else:
        seg = signal_arr
        local_rep = shifted_best[: seg.size]
    time = np.arange(seg.size, dtype=np.float64) / sample_rate

    refined_doppler = best_doppler
    refined_prompt_complex = best_corr[coarse_peak_idx]
    best_fine_mag = -1.0
    for f_dop in fine_grid:
        carrier_hz = if_frequency + float(f_dop)
        val = np.dot(seg * np.exp(-1j * 2.0 * np.pi * carrier_hz * time), local_rep)
        if abs(val) > best_fine_mag:
            best_fine_mag = float(abs(val))
            refined_doppler = float(f_dop)
            refined_prompt_complex = complex(val)

    refined_corr, usable, _ = correlate_prn(
        signal, prn_codes[best_prn], sample_rate, chip_rate, if_frequency, refined_doppler
    )
    peak_idx, post_corr_snr_db, effective_cn0_dbhz, peak_to_next_ratio, epl_error_chips, norm_mag = _score_correlation(
        refined_corr, samples_per_chip, usable, sample_rate, if_frequency + refined_doppler
    )
    prompt_scale = 1.0 if (if_frequency + refined_doppler) == 0.0 else 2.0
    prompt_value = float(refined_prompt_complex.real * prompt_scale / max(usable, 1))
    detected_data_bit = 1 if prompt_value >= 0 else -1

    center = peak_idx if center_offset is None else (center_offset % period)
    half_window_samples = min(half_window_chips * samples_per_chip, period // 2)
    lag_offsets = np.arange(-half_window_samples, half_window_samples + 1, dtype=int)
    profile = norm_mag[(center + lag_offsets) % period]

    return BlindAcquisitionResult(
        detected_prn_id=best_prn,
        detected_offset_samples=peak_idx,
        detected_doppler_hz=refined_doppler,
        detected_data_bit=detected_data_bit,
        prompt_value=prompt_value,
        post_corr_snr_db=post_corr_snr_db,
        effective_cn0_dbhz=effective_cn0_dbhz,
        peak_to_next_ratio=peak_to_next_ratio,
        early_prompt_late_error_chips=epl_error_chips,
        lags_chips=lag_offsets / samples_per_chip,
        correlation_profile=profile,
        prn_scan_scores=prn_scan_scores,
        doppler_frequencies_hz=np.asarray(doppler_grid_hz, dtype=np.float64),
        doppler_scan_scores=prn_doppler_curves[best_prn],
    )


def acquire_navic_signal(
    signal: np.ndarray,
    clean: np.ndarray | None,
    code: np.ndarray,
    sample_rate: float,
    chip_rate: float,
    if_frequency: float = 0.0,
    true_offset: int = 0,
    half_window_chips: int = 6,
    doppler_hz: float = 0.0,
) -> AcquisitionResult:
    """Acquire NavIC PRN code phase and measure post-correlation SNR and C/N0."""
    correlation, usable, samples_per_chip = correlate_prn(
        signal, code, sample_rate, chip_rate, if_frequency, doppler_hz
    )
    corr_len = correlation.size
    true_idx = true_offset % corr_len
    peak_idx, post_corr_snr_db, effective_cn0_dbhz, peak_to_next_ratio, epl_error_chips, norm_mag = _score_correlation(
        correlation, samples_per_chip, usable, sample_rate, if_frequency + doppler_hz
    )

    raw_error = (peak_idx - true_idx + corr_len // 2) % corr_len - corr_len // 2
    code_phase_error_samples = int(raw_error)
    code_phase_error_chips = float(code_phase_error_samples / samples_per_chip)
    acquisition_success = abs(code_phase_error_samples) <= samples_per_chip // 2

    if clean is not None:
        clean_corr, _, _ = correlate_prn(clean, code, sample_rate, chip_rate, if_frequency, doppler_hz)
        clean_prompt = float(np.abs(clean_corr[true_idx]))
        prompt_amplitude_ratio = float(np.abs(correlation[true_idx]) / max(clean_prompt, 1e-12))
        half_window_samples = min(half_window_chips * samples_per_chip, corr_len // 2)
        lag_offsets = np.arange(-half_window_samples, half_window_samples + 1, dtype=int)
        profile = np.abs(correlation[(true_idx + lag_offsets) % corr_len]) / max(clean_prompt, 1e-12)
    else:
        prompt_amplitude_ratio = float(norm_mag[true_idx])
        half_window_samples = min(half_window_chips * samples_per_chip, corr_len // 2)
        lag_offsets = np.arange(-half_window_samples, half_window_samples + 1, dtype=int)
        profile = norm_mag[(true_idx + lag_offsets) % corr_len]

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
    clean: np.ndarray | None,
    code: np.ndarray,
    sample_rate: float,
    chip_rate: float,
    if_frequency: float = 0.0,
    true_offset: int = 0,
    doppler_hz: float = 0.0,
) -> tuple[np.ndarray, AcquisitionResult, AcquisitionResult]:
    """Blank detected DME samples and acquire the NavIC PRN signal."""
    blanked = apply_blanking(received, mask)
    recovered_acq = acquire_navic_signal(
        blanked, clean, code, sample_rate, chip_rate, if_frequency, true_offset=true_offset, doppler_hz=doppler_hz
    )
    unmitigated_acq = acquire_navic_signal(
        received, clean, code, sample_rate, chip_rate, if_frequency, true_offset=true_offset, doppler_hz=doppler_hz
    )
    return blanked, recovered_acq, unmitigated_acq


def reconstruct_navic_in_place(
    received: np.ndarray,
    mask: np.ndarray,
    prn_codes: dict[int, np.ndarray],
    sample_rate: float,
    chip_rate: float,
    if_frequency: float = 0.0,
    acquisition: BlindAcquisitionResult | None = None,
) -> ReconstructionResult:
    """Replace blanked DME samples with the blindly recovered NavIC waveform."""
    received_arr = np.asarray(received, dtype=np.float64)
    mask_bool = np.asarray(mask, dtype=bool)
    blanked = apply_blanking(received_arr, mask_bool)

    acq = acquisition or blind_acquire_navic(
        blanked,
        prn_codes,
        sample_rate,
        chip_rate,
        if_frequency,
    )

    replica, _ = make_prn_replica(prn_codes[acq.detected_prn_id], sample_rate, chip_rate)
    period = replica.size
    n_samples = received_arr.size
    usable = (n_samples // period) * period if n_samples >= period else n_samples
    unblanked_count = int(np.count_nonzero(~mask_bool[:usable]))
    estimated_amplitude = float(abs(acq.prompt_value) * (usable / max(unblanked_count, 1)))

    shifted = np.roll(replica, acq.detected_offset_samples % period)
    spreading = np.resize(shifted, n_samples).astype(np.float64)
    time = np.arange(n_samples, dtype=np.float64) / sample_rate
    carrier_hz = if_frequency + acq.detected_doppler_hz
    estimated_navic = (
        estimated_amplitude
        * float(acq.detected_data_bit)
        * spreading
        * np.cos(2.0 * np.pi * carrier_hz * time)
    )

    reconstructed = received_arr.copy()
    reconstructed[mask_bool] = estimated_navic[mask_bool]
    return ReconstructionResult(
        reconstructed=reconstructed,
        estimated_navic=estimated_navic,
        estimated_amplitude=estimated_amplitude,
        acquisition=acq,
    )


def gap_waveform_similarity(reconstructed: np.ndarray, clean: np.ndarray, truth_mask: np.ndarray) -> float:
    """Return cosine similarity between reconstructed and clean NavIC inside DME gaps."""
    mask_bool = np.asarray(truth_mask, dtype=bool)
    if not np.any(mask_bool):
        return 1.0
    rec_seg = np.asarray(reconstructed, dtype=np.float64)[mask_bool]
    clean_seg = np.asarray(clean, dtype=np.float64)[mask_bool]
    denom = float(np.linalg.norm(rec_seg) * np.linalg.norm(clean_seg))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(rec_seg, clean_seg) / denom)
