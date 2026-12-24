"""Train the previous lead-memory experiment on CALCE L50."""
import argparse
import numpy as np

from anchortrendflow.experiments.lead_memory import HORIZONS, SEEDS, config, run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=["relative"],
                        choices=["adaptive", "none", "strict", "fixed", "single", "gate3", "gate5", "gate8",
                                 "gate_adaptive", "gate_strict", "gate_single", "scaled", "scaled1",
                                 "scaled_strict", "scaled_single", "scaled1_strict", "scaled1_single",
                                 "health", "trend", "spread", "regular", "robust", "relative", "health_single", "health_strict", "trend_single", "trend_strict",
                                 "relative_legacy", "relative_strict", "relative_single", "robust_strict", "robust_single", "spread_strict", "spread_single"])
    parser.add_argument("--horizons", type=int, nargs="+", default=HORIZONS, choices=HORIZONS)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--penalties", type=float, nargs="+", default=[0.])
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    if args.epochs <= 0 or any(p < 0 or not np.isfinite(p) for p in args.penalties):
        parser.error("Expected positive epochs and finite nonnegative penalties")
    for seed in args.seeds:
        for method in args.methods:
            for penalty in args.penalties:
                for h in args.horizons:
                    run(config(method, penalty, args.epochs, h, seed))


if __name__ == "__main__":
    main()
