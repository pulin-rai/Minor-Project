"""Train a temporal detector on stationary-wavelet feature sequences."""

from __future__ import annotations

import argparse
from pathlib import Path
import pickle

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from dme_sim.core import SimulationConfig, generate_trial
from dme_sim.wavelet_model import expand_mask, make_wavelet_feature_bank
from dme_sim.wavelet_sequence import WaveletSequenceDetector


class WaveletDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, count: int, samples: int, seed: int, wavelets: list[str], level: int) -> None:
        self.count = count
        self.samples = samples
        self.seed = seed
        self.wavelets = wavelets
        self.level = level

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.seed + index * 104729)
        config = SimulationConfig(
            samples=self.samples,
            if_frequency=0.0,
            dme_width=int(rng.integers(14, 16)),
            dme_spacing=49,
            dme_events=None,
        )
        trial = generate_trial(config, rng, float(rng.uniform(-15.0, -5.0)), float(rng.uniform(18.0, 30.0)))
        features = make_wavelet_feature_bank(
            trial.received,
            self.wavelets,
            self.level,
            config.dme_spacing,
            config.dme_width,
            config.sample_rate,
            config.dme_if_frequency,
        )
        return torch.from_numpy(features.T), torch.from_numpy(trial.truth_mask.astype(np.float32))


def dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probabilities = torch.sigmoid(logits)
    intersection = (probabilities * target).sum(dim=1)
    denominator = probabilities.sum(dim=1) + target.sum(dim=1)
    return (1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)).mean()


def run_epoch(model, loader, criterion, optimizer=None) -> float:
    model.train(optimizer is not None)
    total = 0.0
    for features, target in loader:
        logits = model(features)
        loss = criterion(logits, target) + 0.5 * dice_loss(logits, target)
        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        total += float(loss.item()) * features.size(0)
    return total / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, threshold: float, guard: int) -> dict[str, float]:
    model.eval()
    detected = true_samples = false_alarms = clean_samples = 0
    for features, target in loader:
        probabilities = torch.sigmoid(model(features)).cpu().numpy()
        truth = target.numpy().astype(bool)
        for row, row_truth in zip(probabilities, truth):
            mask = expand_mask(row >= threshold, guard)
            detected += int(np.count_nonzero(mask & row_truth))
            true_samples += int(np.count_nonzero(row_truth))
            false_alarms += int(np.count_nonzero(mask & ~row_truth))
            clean_samples += int(np.count_nonzero(~row_truth))
    return {
        "detection_probability": detected / max(true_samples, 1),
        "false_alarm_rate": false_alarms / max(clean_samples, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-trials", type=int, default=200)
    parser.add_argument("--validation-trials", type=int, default=40)
    parser.add_argument("--test-trials", type=int, default=40)
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--false-alarm-budget", type=float, default=0.015)
    parser.add_argument("--seed", type=int, default=20260930)
    parser.add_argument("--output", type=Path, default=Path("outputs/wavelet_sequence_detector.pt"))
    args = parser.parse_args()
    wavelets = ["haar", "db4"]
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    train_loader = DataLoader(WaveletDataset(args.train_trials, args.samples, args.seed + 1, wavelets, 3), batch_size=args.batch_size, shuffle=True)
    validation_loader = DataLoader(WaveletDataset(args.validation_trials, args.samples, args.seed + 2, wavelets, 3), batch_size=args.batch_size)
    test_loader = DataLoader(WaveletDataset(args.test_trials, args.samples, args.seed + 3, wavelets, 3), batch_size=args.batch_size)
    model = WaveletSequenceDetector(input_channels=len(wavelets) * 6 + 2)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(8.0))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_state = None
    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, criterion, optimizer)
        validation_loss = run_epoch(model, validation_loader, criterion)
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        print(f"epoch {epoch:02d}: train_loss={train_loss:.4f} validation_loss={validation_loss:.4f}")
    model.load_state_dict(best_state)
    candidates = []
    for threshold in np.arange(0.10, 0.91, 0.01):
        metrics = evaluate(model, validation_loader, float(threshold), guard=1)
        if metrics["false_alarm_rate"] <= args.false_alarm_budget:
            candidates.append((threshold, metrics["detection_probability"], metrics["false_alarm_rate"]))
    if candidates:
        # Spend the validation false-alarm budget on finding as many injected
        # samples as possible. Selecting the highest qualifying threshold
        # systematically favored very low false alarms over detection.
        threshold = float(min(candidates, key=lambda item: item[0])[0])
    else:
        # If no threshold meets the requested budget, choose the safest one
        # and report the miss rather than silently falling back to 0.5.
        threshold = float(min(
            (np.arange(0.10, 0.91, 0.01)),
            key=lambda value: evaluate(model, validation_loader, float(value), guard=1)["false_alarm_rate"],
        ))
    print(f"selected_threshold={threshold:.2f}")
    print("validation:", evaluate(model, validation_loader, threshold, guard=1))
    print("test:", evaluate(model, test_loader, threshold, guard=1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "wavelets": wavelets,
        "level": 3,
        "threshold": threshold,
        "false_alarm_budget": args.false_alarm_budget,
        "guard": 1,
        "input_channels": len(wavelets) * 6 + 2,
    }, args.output)
    print(f"checkpoint: {args.output.resolve()}")


if __name__ == "__main__":
    main()
