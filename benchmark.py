"""Benchmark wavelets and recovery methods across matched simulation conditions."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from dme_sim.core import (
    SimulationConfig,
    acquire,
    amplitude_detector,
    apply_blank,
    apply_soft_weight,
    generate_trial,
    interpolate_masked,
    reconstruct_navic,
    wavelet_detector,
    wavelet_shrink,
)


WAVELETS = ("haar", "db2", "db4", "db6", "sym2", "sym4", "sym6", "coif1", "coif2")
METHODS = ("none", "blank", "interpolate", "reconstruct", "soft", "shrink")


def run_benchmark(output_dir: Path = Path("outputs"), trials: int = 12) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    config = SimulationConfig(samples=4096)
    rows: list[dict[str, object]] = []
    for snr_db in (-20.0, -12.0, -5.0):
        for dme_snr_db in (12.0, 18.0, 24.0):
            for trial_index in range(trials):
                trial = generate_trial(config, np.random.default_rng(9000 + trial_index), snr_db, dme_snr_db)
                detector_options = {"amplitude": amplitude_detector(trial.received, guard=5)}
                for wavelet in WAVELETS:
                    try:
                        detector_options[wavelet] = wavelet_detector(trial.received, wavelet, level=3, threshold_scale=7, guard=5)
                    except ValueError:
                        continue
                for detector_name, (mask, score) in detector_options.items():
                    outputs = {
                        "none": trial.received,
                        "blank": apply_blank(trial.received, mask),
                        "interpolate": interpolate_masked(trial.received, mask),
                        "reconstruct": reconstruct_navic(trial.received, mask, trial.code, config.sample_rate, config.if_frequency),
                        "soft": apply_soft_weight(trial.received, score),
                        "shrink": wavelet_shrink(trial.received, detector_name if detector_name != "amplitude" else "db4"),
                    }
                    for method, output in outputs.items():
                        acquired, _, peak = acquire(output, trial.clean)
                        rows.append({
                            "detector": detector_name,
                            "method": method,
                            "snr_db": snr_db,
                            "dme_snr_db": dme_snr_db,
                            "detection_probability": float(np.mean(mask[trial.truth_mask])) if np.any(trial.truth_mask) else 0.0,
                            "false_alarm_rate": float(np.mean(mask[~trial.truth_mask])),
                            "recovery_mse": float(np.mean((output - trial.clean) ** 2)),
                            "clean_region_mse": float(np.mean((output[~trial.truth_mask] - trial.clean[~trial.truth_mask]) ** 2)),
                            "acquisition_success": int(acquired),
                            "acquisition_peak": peak,
                        })
    _write_csv(rows, output_dir / "recovery_benchmark.csv")
    _write_report(rows, output_dir / "recovery_benchmark.md", trials)
    print(f"Benchmark complete: {len(rows)} rows written to {output_dir.resolve()}")


def _write_csv(rows: list[dict[str, object]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _write_report(rows: list[dict[str, object]], path: Path, trials: int) -> None:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["detector"]), str(row["method"]))].append(row)
    score_rows = []
    for (detector, method), subset in grouped.items():
        mean = lambda key: float(np.mean([float(row[key]) for row in subset]))
        score = mean("recovery_mse") + 8 * (1 - mean("acquisition_success")) + 2 * mean("false_alarm_rate")
        score_rows.append((score, detector, method, mean("recovery_mse"), mean("clean_region_mse"), mean("detection_probability"), mean("false_alarm_rate"), mean("acquisition_success")))
    score_rows.sort()
    lines = [
        "# Recovery Benchmark",
        "",
        f"Matched simulation sweep: {trials} trials per SNR/DME condition, {len(rows)} evaluated cases.",
        "",
        "The score is a ranking aid, not a universal metric: `full recovery MSE + 8*(1-acquisition success) + 2*false alarm rate`. Lower is better. Acquisition is deliberately weighted because the receiver's useful information is more important than waveform cosmetics.",
        "",
        "| Rank | Detector | Method | Full MSE | Clean-region MSE | Pd | Pfa | Acquisition |",
        "|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for rank, row in enumerate(score_rows, 1):
        _, detector, method, full_mse, clean_mse, pd, pfa, acquisition = row
        lines.append(f"| {rank} | {detector} | {method} | {full_mse:.3f} | {clean_mse:.3f} | {pd:.3f} | {pfa:.3f} | {acquisition:.3f} |")
    best = score_rows[0]
    lines += [
        "",
        f"## Recommendation from this sweep",
        "",
        f"The lowest composite score is **{best[1]} + {best[2]}**. Use this as the current default for the simulated conditions, not as a universal claim. The recommended project path remains to compare this result against a held-out parameter set before changing the default.",
        "",
        "## Method meanings",
        "",
        "- `none`: no mitigation baseline.",
        "- `blank`: detected samples replaced by zero.",
        "- `interpolate`: neighboring samples linearly fill the detected interval; included as a deliberately simple baseline.",
        "- `reconstruct`: fit the known NavIC-like code/carrier model on retained samples and estimate the contaminated samples.",
        "- `soft`: continuously attenuate samples according to detector score.",
        "- `shrink`: wavelet-domain soft-thresholding without a binary mask.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run_benchmark()
