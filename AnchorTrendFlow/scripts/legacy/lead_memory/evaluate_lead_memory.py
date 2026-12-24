"""Freeze a validation-only choice, train ablations and test frozen checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from anchortrendflow.experiments.lead_memory import (OUT, HORIZONS, SEEDS, DEVICE, build_bank, config, evaluate,
                             make_model, run, write_json)
from anchortrendflow.paths import DATA_L50

LOCK = OUT / "selection.json"
CANDIDATES = ("scaled", "scaled1")


def experiment(method):
    base, _, steps = method.partition("@")
    return base, int(steps or "500")


def directory(method, h, seed):
    base, epochs = experiment(method)
    return OUT / "runs" / f"{base}_p0_e{epochs}" / f"H{h}_seed{seed}"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(method, h, seed):
    folder = directory(method, h, seed)
    obj = json.loads((folder / "run.json").read_text())
    base, epochs = experiment(method)
    assert obj["config"] == config(base, 0., epochs, h, seed)
    assert len(obj["loss"]) == epochs and np.isfinite(obj["loss"]).all()
    return obj


def select(revision=1):
    lock, candidates = {
        1: (LOCK, CANDIDATES),
        2: (OUT / "selection_health.json", ("scaled1", "health", "trend")),
        3: (OUT / "selection_field.json", ("health", "spread", "robust", "spread@100", "robust@100", "relative@100")),
    }[revision]
    rows, digests = [], {}
    for method in candidates:
        for h in HORIZONS:
            for seed in SEEDS:
                folder = directory(method, h, seed)
                stats = record(method, h, seed)["iid"]
                for filename in ("model.pth", "run.json", "val_iid.npz"):
                    path = folder / filename
                    digests[path.relative_to(OUT).as_posix()] = sha(path)
                with np.load(folder / "val_iid.npz") as f:
                    e = 100 * (np.median(f["samples"], axis=0) - f["reference"])
                assert abs(np.sqrt((e ** 2).mean()) - stats["rmse"]) < 1e-6
                rows.append(dict(method=method, H=h, seed=seed, rmse=stats["rmse"], mae=stats["mae"]))
    frame = pd.DataFrame(rows)
    mean = frame.groupby("method")[["rmse", "mae"]].mean().sort_values(["rmse", "mae"])
    result = dict(selected=mean.index[0], criterion="mean CS2_37 RMSE over H and seeds, then MAE",
                  sampling="10 independent Gaussian paths, coordinatewise median",
                  scores=mean.to_dict(orient="index"), checkpoints=digests,
                  data={name: sha(DATA_L50 / name) for name in [
                      "processed/window_index.csv", "processed/cleaned_cycle_features.csv",
                      "processed/evaluation_labels.csv", "preprocessing/normalizer.joblib"]})
    if not lock.exists():
        write_json(lock, result)
    elif json.loads(lock.read_text()) != result:
        raise ValueError("Selection lock differs from current validation records")
    (OUT / "tables").mkdir(exist_ok=True)
    filename = lock.with_suffix(".csv").name
    frame.to_csv(OUT / "tables" / filename, index=False)
    print(mean, flush=True)
    return result["selected"]


def methods(selected):
    base, epochs = experiment(selected)
    tag = "" if epochs == 500 else f"@{epochs}"
    roster = [selected, base + "_single" + tag, base + "_strict" + tag, "none" + tag]
    if base in ("robust", "relative"):
        roster.append("spread" + tag)
    if base == "relative":
        roster.append("relative_legacy" + tag)
    return roster


def controls(selected):
    for method in methods(selected)[1:]:
        for seed in SEEDS:
            for h in reversed(HORIZONS):
                base, epochs = experiment(method)
                run(config(base, 0., epochs, h, seed))

@lru_cache(None)
def verify_bank(h, scope):
    saved = torch.load(OUT / "banks" / f"{scope}_H{h}.pth", map_location="cpu", weights_only=True)
    expected = build_bank(h, scope)
    assert saved.keys() == expected.keys()
    for name in expected:
        assert torch.equal(saved[name], expected[name]), name
    return True


def test(selected, include_controls):
    chosen = methods(selected) if include_controls else [selected]
    for method in chosen:
        for h in HORIZONS:
            for seed in SEEDS:
                folder = directory(method, h, seed)
                cfg = record(method, h, seed)["config"]
                if cfg["method"] != "none":
                    verify_bank(h, cfg["bank"])
                model = make_model(cfg)
                weights = folder / "model.pth"
                model.load_state_dict(torch.load(weights, map_location=DEVICE, weights_only=True))
                manifest = folder / "evaluation.json"
                if manifest.exists():
                    saved = json.loads(manifest.read_text())
                    if saved["model_sha256"] != sha(weights):
                        raise ValueError("Checkpoint changed after testing")
                    for name, digest in saved["predictions"].items():
                        if sha(folder / name) != digest:
                            raise ValueError("Saved predictions changed after testing")
                    continue
                # Reload and reproduce validation with the original IID noise before any test inference.
                scores = evaluate(model, cfg, "val", None, paired=False)
                assert abs(scores["rmse"] - record(method, h, seed)["iid"]["rmse"]) < 2e-5
                iid = evaluate(model, cfg, "test", folder, paired=False)
                paired = evaluate(model, cfg, "test", folder, paired=True)
                write_json(manifest, dict(model_sha256=sha(weights), iid=iid, paired=paired,
                                          predictions={f: sha(folder / f) for f in
                                                       ["test_iid.npz", "test_predictions.npz"]}))
                print(f"{method} H{h} s{seed} test IID {iid['rmse']:.4f}/{iid['mae']:.4f} "
                      f"paired {paired['rmse']:.4f}/{paired['mae']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--selected-only", action="store_true")
    parser.add_argument("--revision", type=int, choices=[1, 2, 3], default=1)
    args = parser.parse_args()
    selected = select(args.revision)
    if args.controls:
        controls(selected)
    if args.test:
        test(selected, not args.selected_only)


if __name__ == "__main__":
    main()
