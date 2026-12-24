"""Lock CS2_37 selection, train matched controls and evaluate frozen models."""
from __future__ import annotations

import argparse
import hashlib
import json
from functools import lru_cache

import numpy as np
import pandas as pd
import torch

from run_innovation_flow import (OUT, HS, SEEDS, GRID, PREV, PATCH, DATA_L50, base,
                                 config, directory, train)

LOCK = OUT / "selection.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_record(name, h, seed):
    root = directory(name, h, seed)
    obj = read(root / "run.json")
    assert obj["config"] == config(name, h, seed)
    assert len(obj["loss"]) == 100 and np.isfinite(obj["loss"]).all()
    with np.load(root / "val_iid.npz") as val:
        median = np.median(val["samples"], axis=0)
        scores = base.metrics(median, val["reference"])
        for key in scores:
            assert abs(scores[key] - obj["iid"][key]) < 1e-6
    return obj


def lock_selection():
    rows, hashes = [], {}
    old = read(PREV / "selection_field.json")
    ref = read(PATCH / "selection.json")
    assert ref["data"] == old["data"] and ref["selected"] == "medium"
    for path, sha in ref["data"].items():
        assert digest(DATA_L50 / path) == sha
    for name in GRID:
        for h in HS:
            for seed in SEEDS:
                root = directory(name, h, seed)
                obj = check_record(name, h, seed)
                for item in ("model.pth", "run.json", "val_iid.npz"):
                    hashes[(root / item).relative_to(OUT).as_posix()] = digest(root / item)
                rows.append(dict(method=name, H=h, seed=seed, rmse=obj["iid"]["rmse"],
                                 mae=obj["iid"]["mae"], params=obj["trainable"]))
    frame = pd.DataFrame(rows)
    scores = frame.groupby("method")[["rmse", "mae"]].mean().sort_values(["rmse", "mae"])
    winner = scores.index[0]
    record = dict(selected=winner, protocol="CS2_37 macro RMSE, then MAE, 10 iid draws",
                  validation=scores.to_dict(orient="index"), hashes=hashes, data=ref["data"],
                  patchtst_lock=digest(PATCH / "selection.json"),
                  atf_lock=digest(PREV / "selection_field.json"))
    if not LOCK.exists():
        base.write_json(LOCK, record)
    elif read(LOCK) != record:
        raise ValueError("Inputs, selection or validation results changed after locking")
    (OUT / "tables").mkdir(exist_ok=True)
    frame.to_csv(OUT / "tables/selection.csv", index=False)
    print(scores.round(6), flush=True)
    return winner


def variants(winner):
    return [winner, winner + "-no_transfer", winner + "-no_lag", winner + "-neither", winner + "-strict"]


@lru_cache(None)
def check_bank(h, scope):
    bank = torch.load(OUT / "banks" / f"{scope}_H{h}.pth", weights_only=True, map_location="cpu")
    original = torch.load(PREV / "banks" / f"{scope}_H{h}.pth", weights_only=True, map_location="cpu")
    for field, val in base.build_bank(h, scope).items():
        assert torch.equal(bank[field], val) and torch.equal(bank[field], original[field])


def test_one(name, h, seed):
    obj = check_record(name, h, seed)
    cfg = obj["config"]
    check_bank(h, cfg["bank"])
    folder = directory(name, h, seed)
    marker = folder / "evaluation.json"
    weights = folder / "model.pth"
    if marker.exists():
        saved = read(marker)
        assert digest(weights) == saved["model_sha256"]
        for path, sha in saved["predictions"].items():
            assert digest(folder / path) == sha
        return saved
    model = base.make_model(cfg)
    model.load_state_dict(torch.load(weights, map_location=base.DEVICE, weights_only=True))
    val = base.evaluate(model, cfg, "val", None, paired=False)
    assert abs(val["rmse"] - obj["iid"]["rmse"]) < 2e-5
    iid = base.evaluate(model, cfg, "test", folder, paired=False)
    paired = base.evaluate(model, cfg, "test", folder, paired=True)
    result = dict(iid=iid, paired=paired, model_sha256=digest(weights),
                  predictions={f: digest(folder / f) for f in ("test_iid.npz", "test_predictions.npz")})
    base.write_json(marker, result)
    print(f"{name} H{h} s{seed} test {iid['rmse']:.5f} {iid['mae']:.5f}", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    winner = lock_selection()
    names = variants(winner) if args.controls else [winner]
    if args.controls:
        train(names[1:], SEEDS)
    if args.test:
        for name in names:
            for h in HS:
                for seed in SEEDS:
                    test_one(name, h, seed)
