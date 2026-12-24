"""Validation-only retrieval search and paired CC/CV/discharge experiments."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from anchortrendflow.data.capacity_windows import CapacityWindows, encode_history
from anchortrendflow.experiments import capacity as cap
from anchortrendflow.experiments import lead_memory as base
from anchortrendflow.models.lead_memory import InnovationMemory
from anchortrendflow.experiments.capacity_runs import match_origins, run, settings

PROFILES = ("voltage", "increment", "charge", "both", "contrast")
VARIANTS = ("selected", "matched", "input_only", "matched_input")
INPUT_ONLY = dict(profile="contrast", local=3, gain_power=.5, temperature=24., anchor=.65)


@torch.inference_mode()
def select(data, output, device):
    """Rank reference centers, which do not depend on the trained dispersion model."""
    rows = []
    packed = data.bank()
    for h in base.HORIZONS:
        bank, scale = cap.unpack_bank(packed, h, device)
        val = data.windows("val", h)
        x = encode_history(val["curves_ah"], val["capacity_ah"], scale)
        for profile, local, power in product(PROFILES, (3, 5, 7), (.5, 1.)):
            params = dict(profile=profile, local=local, gain_power=power)
            cfg = settings(h, 0, params, "search")
            refs = cap.references(cfg, x, bank)
            for temp, anchor in product((24., 40., 60.), (.55, .65, .75)):
                memory = InnovationMemory(len(cfg["scales"]), temp, anchor)
                drift, mismatch, _, _ = memory(None, refs).unbind(-1)
                pred = x[:, -1:, 0] + (drift + .5*mismatch).cpu().numpy()
                scores = base.metrics(pred * scale.scale_[0] + scale.mean_[0], val["reference"])
                rows.append(dict(**params, temperature=temp, anchor=anchor, H=h, **scores))
    table = pd.DataFrame(rows)
    cols = list(INPUT_ONLY)
    ranking = table.groupby(cols, as_index=False)[["rmse", "mae"]].mean().sort_values(["rmse", "mae"])
    best = ranking[cols].head(1).to_dict("records")[0]
    lock = output / "selection.json"
    if lock.exists() and json.loads(lock.read_text()) != best:
        raise ValueError("Selection changed. Use a fresh --output directory.")
    table.to_csv(output / "validation_centers.csv", index=False)
    ranking.to_csv(output / "ranking.csv", index=False)
    base.write_json(lock, best)
    print(ranking.groupby("profile").head(1).to_string(index=False), flush=True)
    return best


def main(args):
    data = CapacityWindows(paired=True)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    lock = output / "selection.json"
    if args.select or not lock.exists():
        best = select(data, output, args.device)
    else:
        best = json.loads(lock.read_text())
    for variant in args.variants:
        dest = output / variant
        dest.mkdir(parents=True, exist_ok=True)
        packed = data.bank()
        if variant in ("matched", "matched_input"):
            packed = match_origins(packed)
        filename = dest / "bank.npz"
        if filename.exists():
            with np.load(filename, allow_pickle=False) as saved:
                for k, v in packed.items():
                    np.testing.assert_array_equal(saved[k], v)
        else:
            np.savez_compressed(filename, **packed)
        params = INPUT_ONLY if variant in ("input_only", "matched_input") else best
        for h in reversed(base.HORIZONS):
            bank, scale = cap.unpack_bank(packed, h, args.device)
            for seed in base.SEEDS:
                cfg = settings(h, seed, params, variant)
                run(dest / f"H{h}_seed{seed}", cfg, data, bank, scale, args.device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=cap.PAIRED_OUT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--select", action="store_true", help="Recompute validation rankings")
    parser.add_argument("--variants", nargs="*", default=VARIANTS, choices=VARIANTS)
    main(parser.parse_args())
