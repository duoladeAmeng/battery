"""Shared training, checkpoint replay and scoring for both capacity encoders."""
import json
import time

import numpy as np
import pandas as pd
import torch

from anchortrendflow.experiments import capacity as cap
from anchortrendflow.experiments import lead_memory as base
from anchortrendflow.paths import HF_RESULTS


def settings(h, seed, parameters, variant):
    cfg = cap.config(h, seed, 100)
    cfg.update(paired_curves=True, variant=variant, **parameters)
    return cfg


def match_origins(packed):
    """Control only. Match original training identities, never use the original features."""
    root = HF_RESULTS / "innovation_flow/banks"
    old = torch.load(root / "shared_H40.pth", weights_only=True, map_location="cpu")
    keys = set(zip(old["ids"].tolist(), old["origin"].tolist()))
    ids = base.encode_ids(packed["battery"]).tolist()
    use = np.asarray([(i, j) in keys for i, j in zip(ids, packed["origin"])])
    result = dict(packed)
    for key in ("rows", "offset", "valid", "battery", "origin"):
        result[key] = packed[key][use]
    for h in base.HORIZONS:
        old = torch.load(root / f"shared_H{h}.pth", weights_only=True, map_location="cpu")
        valid = result["valid"][:, :h]
        ok = valid.any(1)
        np.testing.assert_array_equal(old["origin"], result["origin"][ok])
        np.testing.assert_array_equal(old["ids"], base.encode_ids(result["battery"][ok]))
        np.testing.assert_array_equal(old["valid"], valid[ok])
        np.testing.assert_allclose(old["offset"], result["offset"][ok, :h], atol=1e-6)
    return result


def run(folder, cfg, data, bank, scale, device):
    folder.mkdir(parents=True, exist_ok=True)
    record = folder / "run.json"
    if record.exists():
        saved = json.loads(record.read_text())
        if cfg != saved["config"]:
            raise ValueError(f"Different configuration in {folder}. Choose another --output.")
        artifacts = ("model.pth", "val_iid.npz", "test_iid.npz")
        if saved.get("verified") and all((folder / name).is_file() for name in artifacts):
            print(f"Reusing {folder}", flush=True)
            return
    start = time.perf_counter()
    h = cfg["horizon"]
    train = data.windows("train", h)
    model, losses = cap.train(cfg, train, bank, scale)
    torch.save(model.state_dict(), folder / "model.pth")
    n_train = len(bank["x"]) if cfg.get("supervision") == "masked" else len(train["reference"])
    result = dict(config=cfg, loss=losses, train_windows=n_train,
                  trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  fit_rows=data.fit_count, bank_origins=len(bank["x"]),
                  valid_pairs=int(bank["valid"].sum()))
    base.write_json(record, result)
    for split in ("val", "test"):
        w = data.windows(split, h)
        q, total = w.pop("curves_ah"), w.pop("capacity_ah")
        paths = cap.predict(model, cfg, bank, scale, q, total)
        restored = cap.predict_capacity(folder, q, total, device)
        np.testing.assert_allclose(restored, paths, rtol=0, atol=1e-6)
        if paths.shape != (cfg["draws"], len(total), h) or not np.isfinite(paths).all():
            raise ValueError("Invalid sample shape or values")
        np.savez_compressed(folder / f"{split}_iid.npz", samples=paths, **w)
        result[split] = dict(windows=len(total), replay_max_abs=float(np.max(abs(restored-paths))),
                             **base.metrics(np.median(paths, axis=0), w["reference"]))
    result["verified"] = True
    base.write_json(record, result)
    print(f"{folder.parent.name} {folder.name} val {result['val']['rmse']:.5f} "
          f"test {result['test']['rmse']:.5f}/{result['test']['mae']:.5f} "
          f"{time.perf_counter()-start:.1f}s", flush=True)


def summarize(data, root, runs, extended=False):
    records = []
    for split in ("val", "test"):
        common_origins = data.windows(split, 40)["origin_cycle"]
        for h in (10, 20, 30, 40):
            window = data.windows(split, h)
            actual = window["reference"]
            common = np.isin(window["origin_cycle"], common_origins)
            assert common.sum() == len(common_origins)
            for variant, folder in runs.items():
                for seed in range(3):
                    run = folder / f"H{h}_seed{seed}"
                    meta = json.loads((run / "run.json").read_text())
                    if variant != "pyramid_local":
                        assert meta["verified"] and meta["config"]["variant"] == folder.name
                        assert meta["config"]["seed"] == seed and meta["config"]["horizon"] == h
                        assert len(meta["loss"]) == meta["config"]["epochs"] == 100
                        assert np.isfinite(meta["loss"]).all()
                    with np.load(run / f"{split}_iid.npz", allow_pickle=False) as archive:
                        for key in ("origin_cycle", "target_cycles", "battery_id"):
                            np.testing.assert_array_equal(archive[key], window[key])
                        np.testing.assert_allclose(archive["reference"], actual, rtol=0, atol=1e-7)
                        paths = archive["samples"].astype(float)
                    assert paths.shape == (10, len(actual), h) and np.isfinite(paths).all()
                    error = (np.median(paths, axis=0) - actual) * 100
                    lo, hi = np.percentile(paths, [10, 90], axis=0)
                    scores = dict(rmse=np.sqrt(np.mean(error**2)), mae=np.mean(abs(error)),
                                  coverage=np.mean((actual >= lo) & (actual <= hi)))
                    if variant != "pyramid_local":
                        np.testing.assert_allclose(scores["rmse"], meta[split]["rmse"], atol=1e-5)
                        np.testing.assert_allclose(scores["mae"], meta[split]["mae"], atol=1e-5)
                    if extended:
                        crps = np.abs(paths-actual).mean() - .5*np.abs(paths[:, None]-paths[None]).mean()
                        scores.update(crps=100*crps, bias=error.mean(), width=(hi-lo).mean()*100,
                                      common_rmse=np.sqrt(np.mean(error[common]**2)),
                                      common_mae=np.mean(abs(error[common])))
                    records.append(dict(split=split, variant=variant, H=h, seed=seed, windows=len(actual),
                                        replay_max_abs=meta.get(split, {}).get("replay_max_abs"), **scores))
    df = pd.DataFrame(records)
    df.to_csv(root / "by_seed.csv", index=False)
    extras = {k: (k, "mean") for k in ("crps", "bias", "width", "common_rmse", "common_mae") if k in df}
    table = df.groupby(["split", "variant", "H"], as_index=False).agg(
        windows=("windows", "first"), rmse=("rmse", "mean"), mae=("mae", "mean"),
        rmse_sd=("rmse", "std"), mae_sd=("mae", "std"), coverage=("coverage", "mean"), **extras)
    table.to_csv(root / "comparison.csv", index=False)
    macro = table.groupby(["split", "variant"])[["rmse", "mae", "coverage", *extras]].mean()
    macro.to_csv(root / "macro.csv")
    print(macro.to_string())
    print(table[table.split == "test"].to_string(index=False))
    return table
