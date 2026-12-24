"""Train discharge-conditioned models, save forecasts, then verify checkpoint replay."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from anchortrendflow.data.capacity_windows import CapacityWindows
from anchortrendflow.experiments import capacity as cap
from anchortrendflow.experiments import lead_memory as base
from anchortrendflow.experiments.capacity_runs import match_origins, run


def main(args):
    data = CapacityWindows()
    selected = json.loads((args.output / "selection.json").read_text()) if (
        set(args.variants) - {"full_grid"}) else {}
    for variant in args.variants:
        dest = args.output / variant
        dest.mkdir(parents=True, exist_ok=True)
        packed = data.bank()
        if variant == "matched":
            packed = match_origins(packed)
        bank_path = dest / "bank.npz"
        if bank_path.exists():
            with np.load(bank_path, allow_pickle=False) as saved:
                for name, values in packed.items():
                    np.testing.assert_array_equal(saved[name], values)
        else:
            np.savez_compressed(bank_path, **packed)
        params = {} if variant == "full_grid" else selected
        for h in args.horizons:
            bank, scale = cap.unpack_bank(packed, h, args.device)
            for seed in args.seeds:
                cfg = cap.config(h, seed, args.epochs, **params)
                cfg["variant"] = variant
                run(dest / f"H{h}_seed{seed}", cfg, data, bank, scale, args.device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=cap.OUT)
    parser.add_argument("--variants", nargs="+", default=["selected", "full_grid", "matched"],
                        choices=["selected", "full_grid", "matched"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--horizons", type=int, nargs="+", choices=base.HORIZONS, default=[40, 30, 20, 10])
    parser.add_argument("--seeds", type=int, nargs="+", default=base.SEEDS)
    main(parser.parse_args())
