"""Parameterized DME-like pulse-pair interference generator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def dme_pulse_envelope(pulse_width_samples: float) -> np.ndarray:
    """Return a smooth DME-like pulse with the requested 50%-voltage width.

    The raised-cosine edges retain a short flat top. An edge transition of
    90% of the half-amplitude duration gives a 10–90% rise time below the
    3 microsecond DME/N limit at the project's 4.092 MHz sample rate.
    """
    if pulse_width_samples <= 0:
        raise ValueError("pulse_width_samples must be positive")
    half_amplitude_width = float(pulse_width_samples)
    edge_width = 0.9 * half_amplitude_width
    flat_width = half_amplitude_width - edge_width
    support_width = int(np.ceil(2 * edge_width + flat_width))
    time = np.arange(support_width, dtype=np.float64)
    envelope = np.ones(support_width, dtype=np.float64)
    rising = time < edge_width
    envelope[rising] = 0.5 - 0.5 * np.cos(np.pi * time[rising] / edge_width)
    falling = time >= edge_width + flat_width
    fall_time = time[falling] - edge_width - flat_width
    envelope[falling] = 0.5 + 0.5 * np.cos(np.pi * fall_time / edge_width)
    return np.clip(envelope, 0.0, 1.0)


@dataclass(frozen=True)
class DMEConfig:
    """DME pulse parameters expressed at the digitized IF sample rate."""

    pulse_width: int = 14
    pair_spacing: int = 49
    events: int | None = None
    min_events: int = 1
    max_events: int = 12
    # After downconversion about NavIC L5 at 1176.45 MHz, this represents
    # the 1176.0 MHz DME reply channel (450 kHz offset; sign is immaterial
    # for the real-valued equivalent baseband waveform).
    carrier_frequency: float = 450e3
    spacing_jitter: int = 1
    width_jitter: int = 1
    power_jitter_db: float = 2.0
    min_event_rate_hz: float = 700.0
    mean_event_rate_hz: float = 2000.0
    max_event_rate_hz: float = 2850.0


def generate_dme_interference(
    samples: int,
    sample_rate: float,
    signal_power: float,
    dme_snr_db: float,
    config: DMEConfig,
    phase: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Generate pulse-shaped DME pairs, a sample mask, and event regions.

    The two pulses in each event are separated by ``pair_spacing`` samples,
    measured at their half-amplitude leading edges. ``pulse_width`` is the
    half-amplitude duration in samples. The default values approximate a
    3.5 microsecond pulse and 12 microsecond X-channel spacing at 4.092 MHz.
    A raised-cosine pulse envelope is modulated at the DME-to-L5 equivalent
    IF. ``dme_snr_db`` controls received interference power relative to the
    clean-signal power; it is not a transmitter-power specification.
    """
    if samples <= 0:
        raise ValueError("samples must be positive")
    if sample_rate <= 0 or signal_power <= 0:
        raise ValueError("sample_rate and signal_power must be positive")
    if config.pulse_width <= 0 or config.pair_spacing <= 0:
        raise ValueError("DME pulse parameters must be positive")
    if config.min_events < 0 or config.max_events < config.min_events:
        raise ValueError("DME event bounds are invalid")
    if not 0 < config.min_event_rate_hz <= config.mean_event_rate_hz <= config.max_event_rate_hz:
        raise ValueError("DME pair-rate bounds are invalid")
    if config.events is not None and config.events < 0:
        raise ValueError("events must be non-negative")

    waveform = np.zeros(samples, dtype=np.float64)
    truth_mask = np.zeros(samples, dtype=bool)
    truth_events: list[tuple[int, int]] = []
    rng = rng or np.random.default_rng()
    requested_events = config.events
    minimum_rate_count = int(np.ceil(config.min_event_rate_hz * samples / sample_rate))
    if requested_events is None:
        mean_count = config.mean_event_rate_hz * samples / sample_rate
        requested_events = int(np.clip(
            rng.poisson(mean_count),
            max(config.min_events, minimum_rate_count),
            config.max_events,
        ))
    else:
        requested_events = max(requested_events, minimum_rate_count)
    candidate_widths = [
        width
        for width in range(config.pulse_width - config.width_jitter, config.pulse_width + config.width_jitter + 1)
        if width > 0 and 3.0e-6 <= width / sample_rate <= 4.0e-6
    ]
    if not candidate_widths:
        raise ValueError("pulse width and sample rate must represent a 3.5 ± 0.5 microsecond DME/N pulse")
    support_width = max(len(dme_pulse_envelope(width)) for width in candidate_widths)
    event_span = config.pair_spacing + config.spacing_jitter + support_width
    minimum_separation = max(
        event_span + 1,
        int(np.ceil(sample_rate / config.max_event_rate_hz)),
    )
    max_events_in_trial = max(1, (samples - event_span) // minimum_separation + 1)
    requested_events = min(requested_events, max_events_in_trial)
    dme_power = signal_power * 10 ** (dme_snr_db / 10)
    time = np.arange(samples, dtype=np.float64) / sample_rate
    carrier = np.cos(2 * np.pi * config.carrier_frequency * time + phase)
    starts: list[int] = []
    attempts = 0
    while len(starts) < requested_events and attempts < requested_events * 50 + 50:
        attempts += 1
        candidate = int(rng.integers(0, max(samples - event_span, 1)))
        if all(abs(candidate - previous) >= minimum_separation for previous in starts):
            starts.append(candidate)
    for start in sorted(starts):
        width = int(rng.choice(candidate_widths))
        valid_spacings = [
            spacing
            for spacing in range(config.pair_spacing - config.spacing_jitter, config.pair_spacing + config.spacing_jitter + 1)
            if abs(spacing / sample_rate - 12e-6) <= 0.25e-6
        ]
        if not valid_spacings:
            raise ValueError("pair_spacing and sample rate cannot represent the 12 microsecond X-channel tolerance")
        pair_spacing = int(rng.choice(valid_spacings))
        second = start + pair_spacing
        pulse_envelope = dme_pulse_envelope(width)
        pulse_support = pulse_envelope.size
        event_end = min(second + pulse_support, samples)
        truth_events.append((start, event_end))
        event_power = dme_power * 10 ** (float(rng.uniform(-config.power_jitter_db, config.power_jitter_db)) / 10)
        pulse_power = np.mean((pulse_envelope * carrier[:pulse_support]) ** 2)
        event_amplitude = np.sqrt(event_power / max(pulse_power, 1e-12))
        for pulse_start in (start, second):
            pulse_end = min(pulse_start + pulse_support, samples)
            if pulse_start >= samples:
                continue
            actual_width = pulse_end - pulse_start
            waveform[pulse_start:pulse_end] += event_amplitude * pulse_envelope[:actual_width] * carrier[pulse_start:pulse_end]
            truth_mask[pulse_start:pulse_end] = True
    return waveform, truth_mask, truth_events
