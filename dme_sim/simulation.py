"""Detection-only Monte Carlo evaluation."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .core import SimulationConfig, amplitude_detector, apply_blanking, generate_trial, wavelet_detector
from .wavelet_model import event_metrics


def evaluate_detector(mask: np.ndarray, trial) -> dict[str, float]:
    truth = trial.truth_mask
    events = event_metrics(mask, truth, trial.truth_events)
    blanked = apply_blanking(trial.received, mask)
    residual_interference_power = float(np.mean((blanked[truth] - trial.clean[truth]) ** 2))
    original_interference_power = float(np.mean((trial.received[truth] - trial.clean[truth]) ** 2))
    return {
        "detection_probability": float(np.mean(mask[truth])),
        "false_alarm_rate": float(np.mean(mask[~truth])),
        "blanking_ratio": float(np.mean(mask)),
        "event_detection_rate": events["event_detection_rate"],
        "false_event_count": events["false_event_count"],
        "blanked_sample_count": float(np.count_nonzero(mask)),
        "residual_interference_power_ratio": residual_interference_power / max(original_interference_power, 1e-12),
    }


def run_experiment(trials: int, seed: int, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    config = SimulationConfig()
    records: list[dict[str, float | str | int]] = []
    for snr_db in (-15.0, -10.0, -5.0):
        for trial_index in range(trials):
            trial = generate_trial(config, np.random.default_rng(seed + trial_index), snr_db, dme_snr_db=18.0)
            detectors = {
                "amplitude": amplitude_detector(trial.received, guard=5),
                "db2": wavelet_detector(trial.received, "db2", level=3, guard=5),
                "db4": wavelet_detector(trial.received, "db4", level=3, guard=5),
            }
            for name, (mask, _) in detectors.items():
                result = evaluate_detector(mask, trial)
                result.update(method=name, snr_db=snr_db, trial=trial_index)
                records.append(result)
    path = output_dir / "detection_metrics.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    report_lines = [
        "# Detection Results",
        "",
        f"Configuration: {trials} trials per SNR point, seed {seed}.",
        "Signal model: 4.092 MHz samples; 1176.0 MHz DME reply relative to NavIC L5 at 1176.45 MHz.",
        "DME/N X pulses: 3.5 μs nominal half-amplitude duration, 12 μs pair spacing, 18 dB received DME-to-clean-signal power.",
        "",
        "| Method | Pd | Pfa | Blanking | Event Pd | False events | Residual power |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in sorted({str(row["method"]) for row in records}):
        subset = [row for row in records if row["method"] == method]
        mean = lambda key: float(np.mean([float(row[key]) for row in subset]))
        report_lines.append(
            f"| {method} | {mean('detection_probability'):.3f} | {mean('false_alarm_rate'):.4f} | "
            f"{mean('blanking_ratio'):.3f} | {mean('event_detection_rate'):.3f} | "
            f"{mean('false_event_count'):.2f} | {mean('residual_interference_power_ratio'):.3f} |"
        )
    (output_dir / "detection_results.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"Detection results written to {path.resolve()}")
