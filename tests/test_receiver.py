import numpy as np

from dme_sim.core import SimulationConfig, amplitude_detector, generate_trial
from dme_sim.receiver import acquire_navic_signal, despread_prompt, make_prn_replica, recover_navic_signal


def test_make_prn_replica_expands_chips():
    code = np.array([1.0, -1.0, 1.0])
    replica, spc = make_prn_replica(code, sample_rate=4.092e6, chip_rate=1.023e6)

    assert spc == 4
    assert replica.shape == (12,)
    np.testing.assert_array_equal(replica[:4], [1.0, 1.0, 1.0, 1.0])
    np.testing.assert_array_equal(replica[4:8], [-1.0, -1.0, -1.0, -1.0])


def test_acquire_navic_signal_finds_zero_lag_in_awgn():
    config = SimulationConfig(samples=4096)
    rng = np.random.default_rng(11)
    trial = generate_trial(config, rng, snr_db=-10.0, dme_snr_db=18.0)
    # Remove DME completely by testing the truth-blanked signal or clean+noise.
    _, blanked_acq, _ = recover_navic_signal(
        trial.received,
        trial.truth_mask,
        trial.clean,
        trial.code,
        config.sample_rate,
        config.chip_rate,
        config.if_frequency,
    )

    assert blanked_acq.acquisition_success
    assert blanked_acq.code_phase_error_samples == 0
    assert blanked_acq.post_corr_snr_db > 20.0
    assert blanked_acq.prompt_amplitude_ratio > 0.85


def test_recover_navic_signal_improves_snr_over_unmitigated_high_dme():
    config = SimulationConfig(samples=4096)
    rng = np.random.default_rng(22)
    trial = generate_trial(config, rng, snr_db=-10.0, dme_snr_db=30.0)
    mask, _ = amplitude_detector(trial.received, guard=5)

    blanked, recovered_acq, unmitigated_acq = recover_navic_signal(
        trial.received,
        mask,
        trial.clean,
        trial.code,
        config.sample_rate,
        config.chip_rate,
        config.if_frequency,
    )

    assert blanked.shape == trial.received.shape
    assert recovered_acq.acquisition_success
    assert recovered_acq.post_corr_snr_db > unmitigated_acq.post_corr_snr_db + 3.0
    assert recovered_acq.peak_to_next_ratio > unmitigated_acq.peak_to_next_ratio


def test_despread_prompt_recovers_positive_symbol():
    config = SimulationConfig(samples=8192)
    rng = np.random.default_rng(33)
    trial = generate_trial(config, rng, snr_db=-10.0, dme_snr_db=24.0)
    blanked, acq, _ = recover_navic_signal(
        trial.received,
        trial.truth_mask,
        trial.clean,
        trial.code,
        config.sample_rate,
        config.chip_rate,
        config.if_frequency,
    )
    symbols = despread_prompt(
        blanked,
        trial.code,
        config.sample_rate,
        config.chip_rate,
        config.if_frequency,
        offset=acq.detected_offset_samples,
    )

    assert symbols.shape == (2,)
    assert np.all(symbols > 0.7)


def test_acquire_short_window_with_arbitrary_code_offset():
    config = SimulationConfig(samples=2048)
    rng = np.random.default_rng(44)
    from dme_sim.core import make_code

    code = make_code(config, rng)
    replica, _ = make_prn_replica(code, config.sample_rate, config.chip_rate)
    true_offset = 1777
    clean = np.roll(replica, true_offset)[: config.samples]
    noise = rng.normal(0.0, np.sqrt(10.0), config.samples)
    acq = acquire_navic_signal(
        clean + noise,
        clean,
        code,
        config.sample_rate,
        config.chip_rate,
        config.if_frequency,
        true_offset=true_offset,
    )

    assert acq.acquisition_success
    assert acq.code_phase_error_samples == 0
    assert acq.prompt_amplitude_ratio > 0.8

