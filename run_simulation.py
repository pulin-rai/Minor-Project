"""Run the selective DME mitigation simulation and write demo artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

from dme_sim.simulation import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=24, help="Monte Carlo trials per SNR point")
    parser.add_argument("--seed", type=int, default=20260930, help="reproducibility seed")
    parser.add_argument("--output", type=Path, default=Path("outputs"), help="artifact directory")
    args = parser.parse_args()
    run_experiment(trials=args.trials, seed=args.seed, output_dir=args.output)


if __name__ == "__main__":
    main()
