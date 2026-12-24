"""CALCE L50 comparison using local Time-Series-Library forecast implementations."""
import argparse
import math
import time
from pathlib import Path

import pandas as pd
import torch
from torch import nn

import run_patchtst as ref
from anchortrendflow.experiments.baselines import Forecast, TS_GRID as GRID, read, tslib_config as config
from anchortrendflow.models.tslib import DLinear

OUT = ref.HF_RESULTS / "tslib"
LIB = Path(DLinear.__file__).parent


def check_inputs():
    src = read(OUT / "source.json")
    for file, sha in src["copies"].items():
        if ref.digest(LIB / file) != sha:
            raise ValueError(f"Model file changed: {file}")
    data = read(ref.OUT / "selection.json")["data"]
    if data != read(ref.HF_RESULTS / "innovation_flow/selection.json")["data"]:
        raise ValueError("Baseline and ATF splits differ")
    for file, sha in data.items():
        if ref.digest(ref.DATA_L50 / file) != sha:
            raise ValueError(f"Data changed: {file}")
    return dict(data=data, sources=ref.digest(OUT / "source.json"))


def folder(model, profile, h, seed, *, shared=False):
    return OUT / ("shared" if shared else "runs") / model / profile / f"H{h}_seed{seed}"


def shared_bank(h):
    return ref.HF_RESULTS / "innovation_flow/banks" / f"shared_H{h}.pth"


def train(cfg, *, shared=False):
    name, profile, h, seed = (cfg[k] for k in ("model", "profile", "pred_len", "seed"))
    dest = folder(name, profile, h, seed, shared=shared)
    if shared:
        cfg = dict(cfg, bank_sha256=ref.digest(shared_bank(h)), loss="masked_MSE")
    dest.mkdir(parents=True, exist_ok=True)
    record, weights = dest / "run.json", dest / "model.pth"
    if record.exists():
        run = read(record)
        if run["config"] != cfg or run["model_sha256"] != ref.digest(weights):
            raise ValueError(f"Configuration or weights changed: {dest}")
        return run
    start = time.monotonic()
    torch.manual_seed(seed)
    net = Forecast(cfg).cuda()
    if shared:
        bank = torch.load(shared_bank(h), map_location="cpu", weights_only=True)
        x = bank["x"].roll(-1, dims=2).cuda()
        y = (bank["x"][:, -1, :1] + bank["offset"]).cuda()
        valid = bank["valid"].bool().cuda()
        assert valid.shape == y.shape and valid.any(1).all() and torch.isfinite(y).all()
        count = int(valid.sum())
    else:
        x, y = ref.tensors("train", h, "MS")
        count = len(x)
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg["lr"], fused=True)
    rng = torch.Generator().manual_seed(seed)
    best, best_epoch, history = math.inf, 0, []
    for epoch in range(1, cfg["epochs"]+1):
        lr = cfg["lr"] * .5*(1+math.cos(math.pi*(epoch-1)/cfg["epochs"]))
        optimizer.param_groups[0]["lr"] = lr
        net.train()
        total = torch.zeros((), device="cuda")
        for idx in torch.randperm(len(x), generator=rng).cuda().split(cfg["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            pred = net(x[idx])[:, :, -1]
            if shared:
                mask = valid[idx]
                loss = ((pred - y[idx]).square() * mask).sum() / mask.sum()
            else:
                loss = nn.functional.mse_loss(pred, y[idx])
            loss.backward()
            optimizer.step()
            total += loss.detach() * (mask.sum() if shared else len(idx))
        stats = ref.evaluate(net, h, "MS", "val")
        history.append(dict(epoch=epoch, lr=lr, train_mse=float(total/count), **stats))
        if stats["rmse"] < best:
            best, best_epoch = stats["rmse"], epoch
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        elif epoch - best_epoch >= cfg["patience"]:
            break
    net.load_state_dict(best_state)
    val = ref.evaluate(net, h, "MS", "val", dest)
    assert abs(best-val["rmse"]) < 1e-6
    torch.save({k: v.cpu() for k, v in best_state.items()}, weights)
    run = dict(config=cfg, train_windows=len(x), best_epoch=best_epoch, history=history,
               trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
               validation=val, model_sha256=ref.digest(weights))
    if shared:
        run["valid_targets"] = count
    ref.write(record, run)
    print(f"{name}/{profile} H{h} s{seed} val={best:.5f} epoch={best_epoch}/{epoch} "
          f"{time.monotonic()-start:.1f}s", flush=True)
    return run


def select():
    lock = check_inputs()
    records, hashes, selected = [], {}, {}
    for name, candidates in GRID.items():
        for profile in candidates:
            for h in ref.HS:
                for seed in ref.SEEDS:
                    cfg = config(name, profile, h, seed)
                    run = train(cfg)
                    dest = folder(name, profile, h, seed)
                    for item in ("model.pth", "run.json", "val_predictions.npz"):
                        path = dest / item
                        hashes[path.relative_to(OUT).as_posix()] = ref.digest(path)
                    records.append(dict(model=name, profile=profile, H=h, seed=seed,
                                        parameters=run["trainable"], best_epoch=run["best_epoch"],
                                        **run["validation"]))
    df = pd.DataFrame(records)
    scores = df.groupby(["model","profile"])[["rmse","mae"]].mean()
    for model in GRID:
        selected[model] = scores.loc[model].sort_values(["rmse","mae"]).index[0]
    lock.update(selected=selected, criterion="CS2_37 mean RMSE over horizons and seeds, then MAE",
                hashes=hashes, grid=GRID)
    file = OUT / "selection.json"
    if file.exists() and read(file) != lock:
        raise ValueError("Validation selection changed")
    if not file.exists():
        ref.write(file, lock)
    (OUT / "tables").mkdir(exist_ok=True)
    df.to_csv(OUT / "tables/selection.csv", index=False)
    scores.to_csv(OUT / "tables/validation.csv")
    print(scores, selected, flush=True)
    return selected


def test(selected, *, shared=False):
    for name, profile in selected.items():
        for h in ref.HS:
            for seed in ref.SEEDS:
                dest = folder(name, profile, h, seed, shared=shared)
                run = read(dest / "run.json")
                net = Forecast(run["config"]).cuda()
                net.load_state_dict(torch.load(dest / "model.pth", weights_only=True, map_location="cuda"))
                val = ref.evaluate(net, h, "MS", "val")
                assert abs(val["rmse"] - run["validation"]["rmse"]) < 1e-6
                file = dest / "test.json"
                if file.exists():
                    assert read(file)["prediction_sha256"] == ref.digest(dest / "test_predictions.npz")
                    continue
                stats = ref.evaluate(net, h, "MS", "test", dest)
                ref.write(file, dict(**stats, prediction_sha256=ref.digest(dest / "test_predictions.npz"),
                                     model_sha256=run["model_sha256"]))
                print(name,h,seed,stats,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--shared", action="store_true", help="also fit locked profiles on the shared pool")
    args = parser.parse_args()
    selected = select()
    if args.shared:
        for name, profile in selected.items():
            for h in ref.HS:
                for seed in ref.SEEDS:
                    train(config(name, profile, h, seed), shared=True)
    if not args.validation_only:
        test(selected)
        if args.shared:
            test(selected, shared=True)
