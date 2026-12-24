"""Retrain paired ATF under the three CALCE comparison protocols."""
import argparse
import json

import numpy as np
import torch

from anchortrendflow.data.capacity_windows import CapacityWindows
from anchortrendflow.experiments import capacity as cap
from anchortrendflow.experiments import lead_memory as base
from anchortrendflow.experiments.capacity_runs import run, settings
from anchortrendflow.paths import PAIRED_BASELINES as OUT

PROTOCOLS = ("complete", "shared", "masked")


def strict_bank(packed, w):
    """Keep only the complete training windows of this horizon, in index order."""
    by_key = {key: i for i, key in enumerate(zip(packed["battery"], packed["origin"]))}
    sel = [by_key[key] for key in zip(w["battery_id"], w["origin_cycle"])]
    h = w["reference"].shape[1]
    result = dict(packed)
    for key in ("valid", "offset"):
        result[key] = packed[key][sel, :h]
    if not result["valid"].all() or len(sel) != len(set(sel)):
        raise ValueError("Invalid complete reference set")
    for key in ("battery", "origin"):
        result[key] = packed[key][sel]
    rows = packed["rows"][sel]
    unique, inverse = np.unique(rows.ravel(), return_inverse=True)
    result["rows"] = inverse.reshape(rows.shape)
    for key, raw in (("curves", "curves_ah"), ("totals", "capacity_ah")):
        result[key] = packed[key][unique]
        np.testing.assert_array_equal(result[key][result["rows"]], w[raw])
    return result


def main(args):
    data = CapacityWindows(paired=True)
    params = json.loads((cap.PAIRED_OUT / "selection.json").read_text())
    shared = data.bank()
    with np.load(cap.PAIRED_OUT / "selected/bank.npz", allow_pickle=False) as original:
        for key, arr in shared.items():
            np.testing.assert_array_equal(original[key], arr)
    for protocol in args.protocols:
        for h in reversed(base.HORIZONS):
            root = OUT / protocol / "AnchorTrendFlow"
            packed = shared
            if protocol == "complete":
                packed = strict_bank(shared, data.windows("train", h))
                root = root / f"H{h}"
            root.mkdir(parents=True, exist_ok=True)
            path = root / "bank.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as saved:
                    for key, arr in packed.items():
                        np.testing.assert_array_equal(saved[key], arr)
            else:
                np.savez_compressed(path, **packed)
            bank, scale = cap.unpack_bank(packed, h, args.device)
            for seed in base.SEEDS:
                cfg = settings(h, seed, params, "selected" if protocol == "shared" else protocol)
                if protocol == "complete":
                    cfg.update(bank="strict")
                if protocol == "masked":
                    cfg.update(supervision="masked", support_prior=True)
                run(root / f"H{h}_seed{seed}", cfg, data, bank, scale, args.device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocols", nargs="+", default=PROTOCOLS, choices=PROTOCOLS)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    main(parser.parse_args())
