import numpy as np

from dme_sim.core import SimulationConfig, amplitude_detector, apply_blanking, generate_trial, wavelet_detector
from dme_sim.dme import DMEConfig, dme_pulse_envelope, generate_dme_interference


def test_detectors_return_stable_masks():
    config = SimulationConfig(samples=4096)
    trial = generate_trial(config, np.random.default_rng(4), snr_db=-8, dme_snr_db=18)
    for detector in (amplitude_detector, lambda signal: wavelet_detector(signal, "db2"), lambda signal: wavelet_detector(signal, "db4")):
        mask, score = detector(trial.received)
        assert mask.shape == trial.received.shape
        assert score.shape == trial.received.shape
        assert mask.dtype == bool


def test_blanking_replaces_only_detected_samples():
    signal = np.arange(5, dtype=float)
    mask = np.array([False, True, False, True, False])

    np.testing.assert_array_equal(apply_blanking(signal, mask), [0, 0, 2, 0, 4])


def test_dme_generator_creates_pulse_pairs_and_truth():
    waveform, mask, events = generate_dme_interference(
        samples=4096,
        sample_rate=4.092e6,
        signal_power=0.5,
        dme_snr_db=18,
        config=DMEConfig(pulse_width=14, pair_spacing=49, events=2),
        rng=np.random.default_rng(7),
    )

    assert waveform.shape == (4096,)
    assert mask.shape == (4096,)
    assert len(events) == 2
    assert np.count_nonzero(mask) > 56
    assert np.any(waveform[mask] != 0)


def test_dme_pulse_duration_and_pair_spacing_match_x_channel_tolerance():
    envelope = dme_pulse_envelope(14)
    half_amplitude = np.flatnonzero(envelope >= 0.5)
    duration_seconds = len(half_amplitude) / 4.092e6

    assert 3.0e-6 <= duration_seconds <= 4.0e-6
    assert abs(49 / 4.092e6 - 12e-6) <= 0.25e-6
