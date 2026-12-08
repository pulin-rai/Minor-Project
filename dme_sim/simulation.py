"""Detection and NavIC post-blanking recovery Monte Carlo evaluation."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

from .core import SimulationConfig, amplitude_detector, apply_blanking, generate_trial, wavelet_detector
from .receiver import BlindAcquisitionResult, blind_acquire_navic, gap_waveform_similarity, reconstruct_navic_in_place, recover_navic_signal
from .wavelet_model import event_metrics, expand_mask, make_wavelet_feature_bank
from .wavelet_sequence import WaveletSequenceDetector


def _load_learned_detector(checkpoint_path: Path):
    if not checkpoint_path.exists():
        return None
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = WaveletSequenceDetector(
        input_channels=checkpoint.get("input_channels", len(checkpoint["wavelets"]) * 6 + 2)
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def evaluate_detector(
    mask: np.ndarray,
    trial,
    config: SimulationConfig | None = None,
) -> dict[str, float]:
    cfg = config or SimulationConfig(samples=trial.received.size)
    truth = trial.truth_mask
    events = event_metrics(mask, truth, trial.truth_events)
    blanked, recovered_acq, unmitigated_acq = recover_navic_signal(
        trial.received,
        mask,
        trial.clean,
        trial.code,
        cfg.sample_rate,
        cfg.chip_rate,
        cfg.if_frequency,
        true_offset=trial.code_offset,
        doppler_hz=trial.doppler_hz,
    )
    prn_codes = {trial.prn_id: trial.code}
    blind_acq = blind_acquire_navic(
        blanked,
        prn_codes,
        cfg.sample_rate,
        cfg.chip_rate,
        cfg.if_frequency,
        center_offset=trial.code_offset,
    )
    rec_res = reconstruct_navic_in_place(
        trial.received,
        mask,
        prn_codes,
        cfg.sample_rate,
        cfg.chip_rate,
        cfg.if_frequency,
        acquisition=blind_acq,
    )
    gap_similarity = gap_waveform_similarity(rec_res.reconstructed, trial.clean, truth)
    residual_interference_power = float(np.mean((rec_res.reconstructed[truth] - trial.clean[truth]) ** 2))
    original_interference_power = float(np.mean((trial.received[truth] - trial.clean[truth]) ** 2))
    return {
        "detection_probability": float(np.mean(mask[truth])),
        "false_alarm_rate": float(np.mean(mask[~truth])),
        "blanking_ratio": float(np.mean(mask)),
        "event_detection_rate": events["event_detection_rate"],
        "false_event_count": events["false_event_count"],
        "blanked_sample_count": float(np.count_nonzero(mask)),
        "residual_interference_power_ratio": residual_interference_power / max(original_interference_power, 1e-12),
        "gap_waveform_match": gap_similarity,
        "post_corr_snr_db": recovered_acq.post_corr_snr_db,
        "unmitigated_post_corr_snr_db": unmitigated_acq.post_corr_snr_db,
        "snr_recovery_db": recovered_acq.post_corr_snr_db - unmitigated_acq.post_corr_snr_db,
        "effective_cn0_dbhz": recovered_acq.effective_cn0_dbhz,
        "acquisition_success": float(recovered_acq.acquisition_success),
        "peak_to_next_ratio": recovered_acq.peak_to_next_ratio,
        "prompt_amplitude_ratio": recovered_acq.prompt_amplitude_ratio,
    }


def run_experiment(trials: int, seed: int, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    config = SimulationConfig()
    checkpoint_path = Path(__file__).resolve().parent.parent / "outputs" / "wavelet_sequence_detector.pt"
    if not checkpoint_path.exists():
        checkpoint_path = output_dir / "wavelet_sequence_detector.pt"
    learned = _load_learned_detector(checkpoint_path)

    records: list[dict[str, float | str | int]] = []
    for snr_db in (-15.0, -10.0, -5.0):
        for trial_index in range(trials):
            trial = generate_trial(config, np.random.default_rng(seed + trial_index), snr_db, dme_snr_db=18.0)
            detectors: dict[str, tuple[np.ndarray, np.ndarray]] = {
                "amplitude": amplitude_detector(trial.received, guard=5),
                "db2": wavelet_detector(trial.received, "db2", level=3, guard=5),
                "db4": wavelet_detector(trial.received, "db4", level=3, guard=5),
            }
            if learned is not None:
                model, checkpoint = learned
                features = make_wavelet_feature_bank(
                    trial.received,
                    checkpoint["wavelets"],
                    checkpoint["level"],
                    config.dme_spacing,
                    config.dme_width,
                    config.sample_rate,
                    config.dme_if_frequency,
                )
                with torch.no_grad():
                    probabilities = torch.sigmoid(model(torch.from_numpy(features.T).unsqueeze(0))).squeeze(0).numpy()
                learned_mask = expand_mask(probabilities >= checkpoint["threshold"], checkpoint.get("guard", 1))
                detectors["learned"] = (learned_mask, probabilities)

            for name, (mask, _) in detectors.items():
                result = evaluate_detector(mask, trial, config=config)
                result.update(method=name, snr_db=snr_db, trial=trial_index)
                records.append(result)

    path = output_dir / "detection_metrics.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

    report_lines = [
        "# Detection and NavIC Recovery Results",
        "",
        f"Configuration: {trials} trials per SNR point, seed {seed}.",
        "Signal model: 4.092 MHz samples; 1176.0 MHz DME reply relative to NavIC L5 at 1176.45 MHz.",
        "DME/N X pulses: 3.5 μs nominal half-amplitude duration, 12 μs pair spacing, 18 dB received DME-to-clean-signal power.",
        "",
        "| Method | Pd | Pfa | Blanking | Event Pd | False events | Residual power | Gap Match | Post-corr SNR (dB) | Recovery (dB) | C/N0 (dB-Hz) | Acq rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in sorted({str(row["method"]) for row in records}):
        subset = [row for row in records if row["method"] == method]
        mean = lambda key: float(np.mean([float(row[key]) for row in subset]))
        report_lines.append(
            f"| {method} | {mean('detection_probability'):.3f} | {mean('false_alarm_rate'):.4f} | "
            f"{mean('blanking_ratio'):.3f} | {mean('event_detection_rate'):.3f} | "
            f"{mean('false_event_count'):.2f} | {mean('residual_interference_power_ratio'):.3f} | "
            f"{mean('gap_waveform_match'):.3f} | {mean('post_corr_snr_db'):.2f} | {mean('snr_recovery_db'):+.2f} | "
            f"{mean('effective_cn0_dbhz'):.2f} | {mean('acquisition_success'):.3f} |"
        )
    (output_dir / "detection_results.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"Detection results written to {path.resolve()}")
