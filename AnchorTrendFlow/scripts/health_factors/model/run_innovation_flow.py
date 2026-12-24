"""Train motion-aware AnchorTrendFlow candidates on the original L50 protocol."""

import argparse

from anchortrendflow.experiments import lead_memory as base
from anchortrendflow.paths import DATA_L50, HF_RESULTS, LEGACY_RESULTS

OUT = HF_RESULTS / "innovation_flow"
PREV = LEGACY_RESULTS / "lead_memory"
PATCH = HF_RESULTS / "patchtst"
HS, SEEDS = base.HORIZONS, base.SEEDS
# Lag-specific precision and feature subsets apply only to the reference keys.
# All nine channels feed the original history encoder.
CHANNELS = [2, 3, 6, 7, 8]
GRID = {
    "motion": (CHANNELS, [50, 20, 8], 1.),
    "pyramid": (CHANNELS, [50, 30, 15, 7], 1.),
    "local": (CHANNELS, [50, 20, 8], 3.),
    "pyramid_local": (CHANNELS, [50, 30, 15, 7], 3.),
    "full_local": ([1] + CHANNELS, [50, 20, 8], 3.),
    "full": ([1] + CHANNELS, [50, 20, 8], 1.),
}


def config(name, h, seed):
    main, _, removal = name.partition("-")
    channels, scales, precision = GRID[main]
    cfg = base.config("relative", 0., 100, h, seed)
    cfg.update(scales=scales, innovation_channels=channels, transfer=removal not in ("no_transfer", "neither"),
               lag_precision=0. if removal in ("no_lag", "neither") else precision,
               bank="strict" if removal == "strict" else "shared")
    return cfg


def directory(name, h, seed):
    return OUT / "runs" / name / f"H{h}_seed{seed}"


def train(names, seeds):
    for seed in seeds:
        for name in names:
            for h in reversed(HS):
                base.run(config(name, h, seed), output_root=OUT, run_name=name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--names", nargs="+", default=list(GRID), choices=GRID)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS, choices=SEEDS)
    args = parser.parse_args()
    train(args.names, args.seeds)
