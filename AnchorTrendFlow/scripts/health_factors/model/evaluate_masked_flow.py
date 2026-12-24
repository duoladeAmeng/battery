"""Freeze masked supervision selection on CS2_37 before testing on CS2_38."""
import argparse

import numpy as np
import pandas as pd
import torch

from run_masked_flow import (OUT, PREV, ORIGINAL, CANDIDATES, VARIANTS, base, HS, SEEDS,
                             config, directory, verify_inputs, read, digest)
from summarize_innovation_flow import matched

TABLE = OUT / "tables"


def metadata(split, h):
    _, _, _, y, ids, origins, targets = base.windows(split, h)
    return dict(reference=y, battery_id=ids, origin_cycle=origins, target_cycles=targets)


def verify_training(name, h, seed):
    root = directory(name, h, seed)
    record = read(root / "run.json")
    cfg = config(name, h, seed)
    assert record["config"] == cfg
    assert len(record["loss"]) == cfg["epochs"] and np.isfinite(record["loss"]).all()
    assert record["trainable"] == 27441
    bank = base.build_bank(h, "shared")
    saved = torch.load(OUT / "banks" / f"shared_H{h}.pth", weights_only=True, map_location="cpu")
    for key in bank:
        assert torch.equal(saved[key], bank[key])
    valid = (base.build_bank(h, "strict") if name == "steps_control" else bank)["valid"]
    assert len(valid) == record["train_windows"]
    assert int(valid.sum()) == record["valid_targets"] and valid.sum(0).tolist() == record["valid_by_lead"]
    weights = torch.load(root / "model.pth", weights_only=True, map_location="cpu")
    rms = weights["offset_velocity.rms"]
    if name != "steps_control":
        expected = base.masked_rms(bank["offset"], valid).clamp_min(.001)
        torch.testing.assert_close(rms, expected)
    else:
        prior = PREV / "runs" / ORIGINAL / root.name / "model.pth"
        torch.testing.assert_close(rms, torch.load(prior, weights_only=True, map_location="cpu")["offset_velocity.rms"])
    assert abs(float(base.relative_penalty(cfg, rms)[9])-record["reference_penalty_at_lead_10"]) < 1e-4
    meta = metadata("val", h)
    samples = matched(root / "val_iid.npz", meta)
    stats = base.metrics(np.median(samples, 0), meta["reference"])
    for key in stats:
        assert abs(stats[key] - record["iid"][key]) < 1e-6
    return dict(method=name, H=h, seed=seed, windows=len(valid), valid_targets=int(valid.sum()),
                updates=cfg["epochs"]*((len(bank["x"])+cfg["batch_size"]-1)//cfg["batch_size"]), **stats)


def lock_selection():
    verify_inputs()
    rows, hashes = [], {}
    for name in VARIANTS:
        for h in HS:
            for seed in SEEDS:
                rows.append(verify_training(name, h, seed))
                for file in ("run.json", "model.pth", "val_iid.npz"):
                    path = directory(name, h, seed) / file
                    hashes[path.relative_to(OUT).as_posix()] = digest(path)
    frame = pd.DataFrame(rows)
    scores = frame.groupby("method")[["rmse","mae"]].mean()
    chosen = scores.loc[list(CANDIDATES)].sort_values(["rmse","mae"]).index[0]
    manifest = dict(selected=chosen, candidates=list(CANDIDATES), excluded_control="steps_control",
                    criterion="CS2_37 mean RMSE across horizons and seeds, then MAE, 10 iid paths",
                    validation=scores.to_dict(orient="index"), hashes=hashes,
                    previous_lock=digest(PREV / "selection.json"),
                    data=read(PREV / "selection.json")["data"],
                    banks={str(h): digest(OUT / "banks" / f"shared_H{h}.pth") for h in HS})
    lock = OUT / "selection.json"
    if lock.exists():
        if read(lock) != manifest:
            raise ValueError("Validation weights, configuration or data changed after selection")
    else:
        base.write_json(lock, manifest)
    TABLE.mkdir(exist_ok=True)
    frame.to_csv(TABLE / "validation.csv", index=False)
    print(scores.round(6), "selected:", chosen, flush=True)
    return chosen


def test_one(name, h, seed):
    cfg = config(name, h, seed)
    folder = directory(name, h, seed)
    marker = folder / "evaluation.json"
    weights = folder / "model.pth"
    dest = folder / "test_iid.npz"
    if marker.exists():
        result = read(marker)
        assert result["model_sha256"] == digest(weights)
        assert result["predictions"][dest.name] == digest(dest)
        return result
    model = base.make_model(cfg)
    model.load_state_dict(torch.load(weights, map_location=base.DEVICE, weights_only=True))
    val = base.evaluate(model, cfg, "val", None, paired=False)
    assert abs(val["rmse"] - read(folder / "run.json")["iid"]["rmse"]) < 1e-6
    iid = base.evaluate(model, cfg, "test", folder, paired=False)
    result = dict(iid=iid, model_sha256=digest(weights), predictions={dest.name: digest(dest)})
    base.write_json(marker, result)
    print(f"{name} H{h} s{seed} test {iid['rmse']:.5f}/{iid['mae']:.5f}", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    lock_selection()
    if args.test:
        for variant in VARIANTS:
            for horizon in HS:
                for s in SEEDS:
                    test_one(variant, horizon, s)
