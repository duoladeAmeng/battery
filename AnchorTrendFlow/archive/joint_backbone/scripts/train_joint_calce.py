"""Select and train a joint L50 trajectory model, then evaluate the frozen choice."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from anchortrendflow.paths import DATA_L50, BASELINE
from anchortrendflow.training import load_windows
from joint_trend import JointTrendModel, DecayTrendModel

OUT = Path(__file__).resolve().parents[1] / "results"
HORIZONS = (10, 20, 30, 40)
CANDIDATES = (("trend", 16), ("trend", 32), ("attention", 16), ("attention", 32))
EPOCHS = (20, 40, 80, 160, 320)


def read_split(split):
    windows = {}
    for horizon in HORIZONS:
        ds, x, y, raw, ids, origins, cycles = load_windows(DATA_L50, split, horizon)
        windows[horizon] = (torch.from_numpy(x), torch.from_numpy(y), raw, ids, origins, cycles)
    return windows, float(ds.scaler.mean_[0]), float(ds.scaler.scale_[0])


def training_tensors(windows):
    x, _, _, ids, origins, _ = windows[10]
    row = {(battery, cycle): i for i, (battery, cycle) in enumerate(zip(ids, origins))}
    target = torch.zeros(len(x), 40)
    mask = torch.zeros_like(target)
    for horizon, (history, y, _, batteries, cycles, _) in windows.items():
        ix = [row[key] for key in zip(batteries, cycles)]
        assert torch.equal(x[ix], history)
        target[ix, :horizon] = y
        mask[ix, :horizon] = 1
    return x, target, mask


def make_model(encoder, width):
    if encoder.startswith("decay"):
        return DecayTrendModel(adaptive=encoder == "decay_gated")
    return JointTrendModel(encoder, width)


def fit(config, seed, train, val, scale):
    torch.manual_seed(seed)
    model = make_model(*config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    x, target, mask = train
    rows = []
    for epoch in range(1, max(EPOCHS) + 1):
        model.train()
        for batch in torch.randperm(len(x)).split(96):
            pred, sigma = model(x[batch])
            square = (pred - target[batch]).square()
            nll = square / (2 * sigma.square()) + sigma.log()
            # Give each ten-lead band equal contribution despite unequal availability.
            band_loss = ((square + .002 * nll) * mask[batch]).reshape(len(batch), 4, 10).sum((0, 2))
            counts = mask[batch].reshape(len(batch), 4, 10).sum((0, 2))
            loss = (band_loss / counts.clamp_min(1)).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
        if epoch in EPOCHS:
            model.eval()
            with torch.no_grad():
                errors = {}
                for h, (vx, vy, *_) in val.items():
                    center, _ = model(vx)
                    errors[str(h)] = float(((center[:, :h]-vy).square().mean().sqrt()) * scale * 100)
            score = np.mean(list(errors.values()))
            name = f"{config[0]}_{config[1]}_s{seed}_e{epoch}"
            torch.save(model.state_dict(), OUT / "checkpoints" / (name + ".pth"))
            rows.append(dict(encoder=config[0], width=config[1], seed=seed, epoch=epoch,
                             score=score, **errors))
    return rows


def main():
    torch.set_num_threads(2)
    (OUT / "checkpoints").mkdir(parents=True, exist_ok=True)
    windows, _, _ = read_split("train")
    train = training_tensors(windows)
    val, mean, scale = read_split("val")
    parser = argparse.ArgumentParser()
    parser.add_argument("--extend", action="store_true")
    extend = parser.parse_args().extend
    rows = pd.read_csv(OUT / "validation_search.csv").to_dict("records") if extend else []
    candidates = (("decay", 0), ("decay_gated", 16)) if extend else CANDIDATES
    for config in candidates:
        for seed in range(3):
            rows.extend(fit(config, seed, train, val, scale))
            pd.DataFrame(rows).to_csv(OUT / "validation_search.csv", index=False)
        print("Completed validation", config, flush=True)
    ranking = pd.DataFrame(rows).groupby(["encoder", "width", "epoch"]).score.mean().sort_values()
    encoder, width, epoch = ranking.index[0]
    config = dict(encoder=encoder, width=int(width), epoch=int(epoch),
                  validation_macro_rmse=float(ranking.iloc[0]), soh_scale=scale, soh_mean=mean)
    (OUT / "selection.json").write_text(json.dumps(config, indent=2))
    test, _, _ = read_split("test")
    results = []
    for seed in range(3):
        model = make_model(encoder, int(width))
        model.load_state_dict(torch.load(OUT / "checkpoints" / f"{encoder}_{width}_s{seed}_e{epoch}.pth",
                                         weights_only=True))
        model.eval()
        torch.save(model.state_dict(), OUT / f"model_seed{seed}.pth")
        for split, group in (("val", val), ("test", test)):
            for h, (x, _, actual, ids, origins, cycles) in group.items():
                with torch.no_grad():
                    center, sigma = model(x)
                pred = center.numpy()[:, :h] * scale + mean
                errors = (pred - actual) * 100
                results.append(dict(split=split, H=h, seed=seed, windows=len(x),
                                    rmse=np.sqrt((errors**2).mean()), mae=np.abs(errors).mean()))
                np.savez_compressed(OUT / f"{split}_H{h}_seed{seed}.npz", prediction=pred,
                                    marginal_std=sigma.numpy()*scale, reference=actual,
                                    battery_id=ids, origin_cycle=origins, target_cycles=cycles)
    df = pd.DataFrame(results)
    df.to_csv(OUT / "metrics_by_seed.csv", index=False)
    summary = df.groupby(["split","H"]).agg(rmse=("rmse","mean"),std=("rmse","std"),
                                             mae=("mae","mean")).reset_index()
    old = pd.read_csv(BASELINE / "tables/summary.csv")[["split","H","rmse","mae","baseline","windows"]]
    merged = summary.merge(old,on=["split","H"],suffixes=("_new","_old"))
    merged.to_csv(OUT/"comparison.csv",index=False)
    print(config, flush=True)
    print(merged.to_string(index=False),flush=True)

if __name__ == "__main__":
    main()

