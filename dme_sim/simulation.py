"""Experiment orchestration and plots."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .core import (
    SimulationConfig,
    acquire,
    amplitude_detector,
    apply_blank,
    generate_trial,
    receiver_metrics,
    wavelet_detector,
)


def _event_scores(predicted: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    truth_events = np.flatnonzero(truth)
    predicted_events = np.flatnonzero(predicted)
    if truth_events.size == 0:
        return 0.0, float(predicted_events.size > 0)
    hits = np.count_nonzero(predicted[truth_events])
    false_alarm = np.count_nonzero(predicted[~truth]) / max(np.count_nonzero(~truth), 1)
    return float(hits / truth_events.size), float(false_alarm)


def _evaluate_method(name: str, trial, detector, reference: np.ndarray) -> dict[str, float]:
    predicted, _ = detector(trial.received)
    mitigated = apply_blank(trial.received, predicted)
    acquired, _, peak = acquire(mitigated, reference)
    detection, false_alarm = _event_scores(predicted, trial.truth_mask)
    metrics = receiver_metrics(trial.clean, mitigated, trial.truth_mask)
    metrics.update(
        method=name,
        detection_probability=detection,
        false_alarm_rate=false_alarm,
        blanking_ratio=float(np.mean(predicted)),
        acquisition_success=float(acquired),
        acquisition_peak=peak,
        lock_loss=float(not acquired),
    )
    return metrics


def run_experiment(trials: int, seed: int, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    config = SimulationConfig()
    rng = np.random.default_rng(seed)
    snr_points = (-15.0, -10.0, -5.0)
    records: list[dict[str, float]] = []
    example = None
    for snr_db in snr_points:
        for trial_index in range(trials):
            trial = generate_trial(config, rng, snr_db, dme_snr_db=18.0)
            reference = trial.clean
            methods = {
                "amplitude": lambda signal: amplitude_detector(signal),
                "db2": lambda signal: wavelet_detector(signal, "db2"),
                "db4": lambda signal: wavelet_detector(signal, "db4"),
            }
            for name, detector in methods.items():
                result = _evaluate_method(name, trial, detector, reference)
                result.update(snr_db=snr_db, trial=trial_index)
                records.append(result)
            if example is None:
                example = (trial, methods)
    _write_metrics(records, output_dir / "metrics.csv")
    _write_report(records, output_dir / "results_report.md", trials, seed)
    _plot_overview(example, output_dir / "overview.png")
    _plot_detector_comparison(records, output_dir / "detector_comparison.png")
    _plot_acquisition(records, output_dir / "acquisition_comparison.png")
    print(f"Completed {len(records)} method evaluations. Artifacts written to {output_dir.resolve()}")


def _write_metrics(records: list[dict[str, float]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def _write_report(records: list[dict[str, float]], path: Path, trials: int, seed: int) -> None:
    methods = sorted({str(record["method"]) for record in records})
    lines = [
        "# Simulation Results",
        "",
        f"Run configuration: `{trials}` trials per SNR point, seed `{seed}`.",
        "",
        "This report evaluates a simplified NavIC-like BPSK IF signal with additive DME pulse pairs and AWGN. It is intended for a basic demonstrator, not as a calibrated NavIC receiver result.",
        "",
        "| Method | Pd | Pfa | Blanking ratio | SPR | C/N0 proxy (dB) | Acquisition | Lock loss |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in methods:
        subset = [record for record in records if record["method"] == method]
        mean = lambda key: np.mean([record[key] for record in subset])
        lines.append(f"| {method} | {mean('detection_probability'):.3f} | {mean('false_alarm_rate'):.4f} | {mean('blanking_ratio'):.3f} | {mean('signal_preservation_ratio'):.3f} | {mean('cn0_proxy_db'):.2f} | {mean('acquisition_success'):.3f} | {mean('lock_loss'):.3f} |")
    lines += [
        "",
        "## Interpretation",
        "",
        "The wavelet methods use stationary-wavelet detail energy and a robust median/MAD threshold. Binary blanking is applied only to detected local regions with a small guard interval. The signal-preservation ratio is defined here as the fraction of output samples that remain nonzero; it is a project metric, not a universal GNSS standard.",
        "",
        "Position error is not estimated in this first demonstrator because no satellite geometry or navigation solution is modeled. The next receiver-level extension should add multiple satellite channels, code/carrier tracking, and a pseudorange-based position solution.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_overview(example, path: Path) -> None:
    trial, methods = example
    wavelet_mask, _ = methods["db4"](trial.received)
    figure, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(trial.received, linewidth=0.7, label="received")
    axes[0].plot(trial.clean, linewidth=0.7, alpha=0.8, label="clean reference")
    axes[0].set_title("Simplified NavIC-like IF with DME pulse pairs")
    axes[0].legend()
    axes[1].plot(np.abs(trial.received), linewidth=0.7)
    axes[1].set_title("Received amplitude")
    axes[2].plot(wavelet_mask.astype(float), linewidth=0.8, color="tab:red")
    axes[2].set_title("db4 selective blanking mask")
    axes[2].set_ylim(-0.1, 1.1)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _plot_detector_comparison(records, path: Path) -> None:
    methods = sorted({record["method"] for record in records})
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for method in methods:
        subset = [record for record in records if record["method"] == method]
        snrs = sorted({record["snr_db"] for record in subset})
        means = lambda key: [np.mean([record[key] for record in subset if record["snr_db"] == snr]) for snr in snrs]
        axes[0].plot(snrs, means("detection_probability"), marker="o", label=method)
        axes[1].plot(snrs, means("blanking_ratio"), marker="o", label=method)
    axes[0].set(title="Detection probability", xlabel="SNR (dB)", ylabel="Pd")
    axes[1].set(title="Selective blanking cost", xlabel="SNR (dB)", ylabel="Blanking ratio")
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _plot_acquisition(records, path: Path) -> None:
    methods = sorted({record["method"] for record in records})
    figure, axis = plt.subplots(figsize=(7, 4))
    for method in methods:
        subset = [record for record in records if record["method"] == method]
        snrs = sorted({record["snr_db"] for record in subset})
        values = [np.mean([record["acquisition_success"] for record in subset if record["snr_db"] == snr]) for snr in snrs]
        axis.plot(snrs, values, marker="o", label=method)
    axis.set(title="Acquisition success after mitigation", xlabel="SNR (dB)", ylabel="Success rate")
    axis.set_ylim(-0.05, 1.05)
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
