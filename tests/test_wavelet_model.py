import numpy as np

from dme_sim.wavelet_model import event_metrics, expand_mask, make_wavelet_feature_bank, make_wavelet_features


def test_wavelet_features_preserve_sample_count():
    signal = np.random.default_rng(5).normal(size=257)
    features = make_wavelet_features(signal, "db2", level=2)

    assert features.shape == (257, 5)
    assert np.isfinite(features).all()


def test_wavelet_feature_bank_concatenates_families():
    signal = np.random.default_rng(6).normal(size=128)
    features = make_wavelet_feature_bank(signal, ["haar", "db4"], level=2, pair_spacing=20, pulse_width=8)

    assert features.shape == (128, 12)
    assert np.isfinite(features).all()


def test_expand_mask_preserves_runs_and_guard():
    mask = np.zeros(20, dtype=bool)
    mask[10] = True

    expanded = expand_mask(mask, guard=2)

    assert expanded[8:13].all()
    assert not expanded[6]


def test_event_metrics_scores_one_complete_pair():
    truth = np.zeros(40, dtype=bool)
    truth[5:8] = True
    truth[15:18] = True

    metrics = event_metrics(truth.copy(), truth, [(5, 18)])

    assert metrics["event_detection_rate"] == 1.0
    assert metrics["false_event_count"] == 0.0
