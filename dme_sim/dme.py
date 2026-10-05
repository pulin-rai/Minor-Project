"""Parameterized DME-like pulse-pair interference generator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DMEConfig:
    """DME pulse parameters expressed at the digitized IF sample rate."""

    pulse_width: int = 14
    pair_spacing: int = 49
    events: int | None = None
    min_events: int = 1
    max_events: int = 12
    carrier_frequency: float = 250e3
    spacing_jitter: int = 3
    width_jitter: int = 2
    power_jitter_db: float = 2.0
    mean_event_count: float = 5.0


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

    The two pulses in each event are separated by ``pair_spacing`` samples.
    Each pulse has a Gaussian envelope, modulated at the digitized IF. The
    amplitude is normalized so the peak pulse power is the requested DME
    power relative to the clean-signal power.
    """
    if samples <= 0:
        raise ValueError("samples must be positive")
    if sample_rate <= 0 or signal_power <= 0:
        raise ValueError("sample_rate and signal_power must be positive")
    if config.pulse_width <= 0 or config.pair_spacing <= 0:
        raise ValueError("DME pulse parameters must be positive")
    if config.min_events < 0 or config.max_events < config.min_events:
        raise ValueError("DME event bounds are invalid")
    if config.events is not None and config.events < 0:
        raise ValueError("events must be non-negative")

    waveform = np.zeros(samples, dtype=np.float64)
    truth_mask = np.zeros(samples, dtype=bool)
    truth_events: list[tuple[int, int]] = []
    event_span = config.pair_spacing + config.pulse_width
    rng = rng or np.random.default_rng()
    requested_events = config.events
    if requested_events is None:
        requested_events = int(np.clip(
            rng.poisson(config.mean_event_count),
            config.min_events,
            config.max_events,
        ))
    requested_events = min(requested_events, max(samples // max(event_span + 1, 1), 0))
    dme_power = signal_power * 10 ** (dme_snr_db / 10)
    time = np.arange(samples, dtype=np.float64) / sample_rate
    carrier = np.cos(2 * np.pi * config.carrier_frequency * time + phase)
    starts: list[int] = []
    min_separation = event_span + config.pulse_width
    attempts = 0
    while len(starts) < requested_events and attempts < requested_events * 50 + 50:
        attempts += 1
        candidate = int(rng.integers(0, max(samples - event_span, 1)))
        if all(abs(candidate - previous) >= min_separation for previous in starts):
            starts.append(candidate)
    for start in sorted(starts):
        width = max(2, config.pulse_width + int(rng.integers(-config.width_jitter, config.width_jitter + 1)))
        pair_spacing = max(width + 1, config.pair_spacing + int(rng.integers(-config.spacing_jitter, config.spacing_jitter + 1)))
        second = start + pair_spacing
        event_end = min(second + width, samples)
        truth_events.append((start, event_end))
        event_power = dme_power * 10 ** (float(rng.uniform(-config.power_jitter_db, config.power_jitter_db)) / 10)
        pulse_time = np.arange(width, dtype=np.float64)
        pulse_center = (width - 1) / 2
        pulse_sigma = max(width / 6, 1.0)
        pulse_envelope = np.exp(-0.5 * ((pulse_time - pulse_center) / pulse_sigma) ** 2)
        pulse_power = np.mean((pulse_envelope * carrier[:width]) ** 2)
        event_amplitude = np.sqrt(event_power / max(pulse_power, 1e-12))
        for pulse_start in (start, second):
            pulse_end = min(pulse_start + width, samples)
            if pulse_start >= samples:
                continue
            actual_width = pulse_end - pulse_start
            waveform[pulse_start:pulse_end] += event_amplitude * pulse_envelope[:actual_width] * carrier[pulse_start:pulse_end]
            truth_mask[pulse_start:pulse_end] = True
    return waveform, truth_mask, truth_events
