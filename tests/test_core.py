import numpy as np

from dme_sim.core import SimulationConfig, amplitude_detector, generate_trial, wavelet_detector


def test_detectors_return_stable_masks():
    config = SimulationConfig(samples=4096)
    trial = generate_trial(config, np.random.default_rng(4), snr_db=-8, dme_snr_db=18)
    for detector in (amplitude_detector, lambda signal: wavelet_detector(signal, "db2"), lambda signal: wavelet_detector(signal, "db4")):
        mask, score = detector(trial.received)
        assert mask.shape == trial.received.shape
        assert score.shape == trial.received.shape
        assert mask.dtype == bool
