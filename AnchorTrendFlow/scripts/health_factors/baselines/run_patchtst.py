"""Train PatchTST on the audited CALCE L50 windows, select on CS2_37, then test."""
from __future__ import annotations

import argparse
import json
import math
import time
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import mse_loss

from anchortrendflow.data.lead_bank import windows
from anchortrendflow.experiments.baselines import (HS, SEEDS, PATCH_GRID as GRID, digest,
                                                   errors, patch_config as config, write)
from anchortrendflow.models import patchtst
from anchortrendflow.paths import DATA_L50, HF_RESULTS

OUT = HF_RESULTS / "patchtst"


def folder(name, h, seed, mode="MS"):
    return OUT / "runs" / f"{mode}_{name}" / f"H{h}_seed{seed}"


@lru_cache(None)
def tensors(split, h, mode):
    source, x, y, raw, ids, origins, targets = windows(split, h)
    # Place the target last as required by the original multivariate-to-single convention.
    inputs = np.roll(x, -1, axis=2) if mode == "MS" else x[:, :, :1]
    np.testing.assert_array_equal(inputs[:, :, -1], x[:, :, 0])
    np.testing.assert_allclose(y * source.scaler.scale_[0] + source.scaler.mean_[0], raw, atol=1e-6)
    assert len(np.unique(origins)) == len(origins) or split == "train"
    return torch.as_tensor(inputs.copy(), device="cuda"), torch.as_tensor(y, device="cuda")


def make(cfg):
    return patchtst.Model(SimpleNamespace(**cfg), cfg["patch_len"], cfg["stride"]).cuda()


@torch.no_grad()
def evaluate(model, h, mode, split, dest=None):
    model.eval()
    x, _ = tensors(split, h, mode)
    source, _, _, actual, ids, origins, targets = windows(split, h)
    z = torch.cat([model(part)[:, :, -1] for part in x.split(64)]).cpu().numpy()
    pred = (z * source.scaler.scale_[0] + source.scaler.mean_[0]).astype("float32")
    if not np.isfinite(pred).all() or pred.shape != actual.shape:
        raise ValueError("Invalid predictions")
    if dest is not None:
        np.savez_compressed(dest / f"{split}_predictions.npz", prediction=pred, reference=actual,
                            battery_id=ids, origin_cycle=origins, target_cycles=targets)
    return errors(pred, actual)


def train(name, h, seed, mode="MS", *, shared=None):
    cfg, dest = config(name, h, seed, mode), folder(name, h, seed, mode)
    if shared is not None:
        if mode != "MS":
            raise ValueError("The shared-pool control requires all channels")
        dest = shared / "patchtst_shared" / dest.name
        bank_path = shared / "banks" / f"shared_H{h}.pth"
        cfg.update(bank_sha256=digest(bank_path), loss="masked_MSE")
    dest.mkdir(parents=True, exist_ok=True)
    record, weights = dest / "run.json", dest / "model.pth"
    if record.exists():
        saved = json.loads(record.read_text())
        if saved["config"] != cfg or saved["model_sha256"] != digest(weights):
            raise ValueError(f"Unmatched checkpoint in {dest}")
        return saved
    start = time.monotonic()
    torch.manual_seed(seed)
    model = make(cfg)
    if shared is None:
        x, y = tensors("train", h, mode)
    else:
        bank = torch.load(bank_path, map_location="cpu", weights_only=True)
        x = bank["x"].roll(-1, dims=2).cuda()  # SOH goes last
        y = (bank["x"][:, -1, :1] + bank["offset"]).cuda()
        valid = bank["valid"].bool().cuda()
        assert valid.shape == y.shape and valid.any(1).all() and torch.isfinite(y).all()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], fused=True)
    rng = torch.Generator().manual_seed(seed)
    best, best_epoch, history = math.inf, 0, []
    for epoch in range(1, cfg["epochs"] + 1):
        # TSLib applies type1 after each epoch. The first two epochs thus use the initial LR.
        factor = (0.5 ** max(0, epoch-2) if cfg["schedule"] == "type1"
                  else .5 * (1 + math.cos(math.pi * (epoch-1) / cfg["epochs"])))
        optimizer.param_groups[0]["lr"] = cfg["lr"] * factor
        model.train()
        total = torch.zeros((), device="cuda")
        for idx in torch.randperm(len(x), generator=rng).cuda().split(cfg["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x[idx])[:, :, -1]
            if shared is None:
                loss = mse_loss(prediction, y[idx])
            else:
                mask = valid[idx]
                loss = ((prediction - y[idx]).square() * mask).sum() / mask.sum()
            loss.backward()
            optimizer.step()
            total += loss.detach() * (len(idx) if shared is None else mask.sum())
        val = evaluate(model, h, mode, "val")
        history.append(dict(epoch=epoch, lr=cfg["lr"]*factor, train_mse=float(total/(len(x) if shared is None else valid.sum())), **val))
        if val["rmse"] < best:
            best, best_epoch = val["rmse"], epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= cfg["patience"]:
            break
    torch.save({k: v.cpu() for k, v in best_state.items()}, weights)
    model.load_state_dict(best_state)
    val = evaluate(model, h, mode, "val", dest)
    assert abs(val["rmse"] - best) < 1e-6
    obj = dict(model="PatchTST", config=cfg, train_windows=len(x), best_epoch=best_epoch,
               trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
               model_sha256=digest(weights), validation=val, history=history)
    if shared is not None:
        obj["valid_targets"] = int(valid.sum())
    write(record, obj)
    print(f"{mode}/{name} H{h} seed {seed}: val {best:.4f}, epoch {best_epoch}/{epoch}, "
          f"{time.monotonic()-start:.1f}s", flush=True)
    return obj


def select():
    rows = []
    for name in GRID:
        for h in HS:
            for seed in SEEDS:
                obj = train(name, h, seed)
                rows.append(dict(profile=name, H=h, seed=seed, best_epoch=obj["best_epoch"],
                                 parameters=obj["trainable"], **obj["validation"]))
    table = pd.DataFrame(rows)
    scores = table.groupby("profile")[["rmse", "mae"]].mean().sort_values(["rmse", "mae"])
    selected = scores.index[0]
    manifest = dict(selected=selected, criterion="CS2_37 mean RMSE across horizons and seeds, then MAE",
                    validation=scores.to_dict(orient="index"),
                    checkpoints={str(path.relative_to(OUT).as_posix()): digest(path)
                                 for path in sorted((OUT / "runs").glob("MS_*/*/model.pth"))},
                    data={name: digest(DATA_L50 / name) for name in [
                        "processed/window_index.csv", "processed/cleaned_cycle_features.csv",
                        "processed/evaluation_labels.csv", "preprocessing/normalizer.joblib"]})
    lock = OUT / "selection.json"
    if lock.exists() and json.loads(lock.read_text()) != manifest:
        raise ValueError("Validation lock changed")
    if not lock.exists():
        write(lock, manifest)
    (OUT / "tables").mkdir(exist_ok=True)
    table.to_csv(OUT / "tables/selection.csv", index=False)
    print(scores, flush=True)
    return selected


def test(name, mode, *, shared=None):
    for h in HS:
        for seed in SEEDS:
            dest = folder(name, h, seed, mode)
            if shared is not None:
                dest = shared / "patchtst_shared" / dest.name
            obj = train(name, h, seed, mode, shared=shared)
            model = make(obj["config"])
            model.load_state_dict(torch.load(dest / "model.pth", map_location="cuda", weights_only=True))
            val = evaluate(model, h, mode, "val")
            assert abs(val["rmse"] - obj["validation"]["rmse"]) < 1e-6
            test_file = dest / "test.json"
            if test_file.exists():
                saved = json.loads(test_file.read_text())
                if saved["prediction_sha256"] != digest(dest / "test_predictions.npz"):
                    raise ValueError(f"Unmatched predictions in {dest}")
                continue
            stats = evaluate(model, h, mode, "test", dest)
            write(dest / "test.json", dict(**stats, prediction_sha256=digest(dest / "test_predictions.npz")))
            print(f"{mode}/{name} H{h} seed {seed}: test {stats['rmse']:.4f}/{stats['mae']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("The CALCE benchmark requires CUDA")
    meta = json.loads((OUT / "source.json").read_text())
    if digest(Path(patchtst.__file__)) != meta["vendored_sha256"]:
        raise ValueError("PatchTST source differs from the recorded snapshot")
    selected = select()
    # SOH-only sensitivity uses exactly the selected MS hyperparameters.
    for h in HS:
        for seed in SEEDS:
            train(selected, h, seed, "S")
    if not args.validation_only:
        for name in dict.fromkeys([selected, "tslib"]):
            test(name, "MS")
        test(selected, "S")


if __name__ == "__main__":
    main()
