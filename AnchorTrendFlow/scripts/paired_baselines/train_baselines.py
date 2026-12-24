"""Rerun the locked CALCE baselines on the same paired capacity histories as ATF."""
import argparse
import math
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from anchortrendflow.data.capacity import PAIRED_DATA
from anchortrendflow.data.capacity_windows import CapacityWindows, Scale, encode_history
from anchortrendflow.experiments import capacity as cap
from anchortrendflow.experiments import baselines as ref
from anchortrendflow.models import patchtst
from anchortrendflow.paths import DATA_L50, PAIRED_BASELINES as OUT

PROFILES = {"DLinear": "avg7_0.005", "iTransformer": "medium",
            "TimeMixer": "mixed_1", "PatchTST": "medium"}
EXTRA = ("DLinear+Mix", "PatchTST+Mix")
POOLS = ("complete", "shared")
ATF = "AnchorTrendFlow"
MASKED = ATF + "-mask"


def directory(pool, name, h, seed):
    root = OUT / pool / name
    if name == MASKED:
        if pool != "shared":
            raise ValueError("The masked model uses shared targets")
        root = OUT / "masked" / ATF
    elif name == ATF and pool == "complete":
        root = root / f"H{h}"
    return root / f"H{h}_seed{seed}"


def configuration(name, pool, h, seed):
    model = name.removesuffix("+Mix")
    profile = PROFILES[model]
    cfg = (ref.patch_config(profile, h, seed) if model == "PatchTST"
           else ref.tslib_config(model, profile, h, seed))
    cfg.update(model=model, profile=profile, enc_in=201, c_out=201, pool=pool,
               input="paired_capacity", mix=name in EXTRA,
               loss="masked_MSE" if pool == "shared" else "MSE")
    return cfg


class Forecast(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.net = (patchtst.Model(SimpleNamespace(**cfg), cfg["patch_len"], cfg["stride"])
                    if cfg["model"] == "PatchTST" else ref.Forecast(cfg))
        self.mix = None
        if cfg["mix"]:
            # A separate control for channel-independent backbones. Initially
            # identical to the original forecast. Learn from predicted curve changes.
            self.mix = nn.Linear(cfg["enc_in"]-1, 1, bias=False)
            nn.init.zeros_(self.mix.weight)

    def forward(self, x):
        y = self.net(x)
        soh = y[:, :, -1]
        if self.mix is not None:
            soh = soh + self.mix(y[:, :, :-1] - x[:, -1:, :-1]).squeeze(-1)
        return soh


def target_last(x):
    if x.shape[1:] != (50, 201) or not torch.isfinite(x).all():
        raise ValueError("Expected finite [B,50,201] paired histories")
    out = x.roll(-1, dims=2)
    assert torch.equal(out[:, :, -1], x[:, :, 0]) and torch.equal(out[:, :, :-1], x[:, :, 1:])
    return out


def batches(data, h, pool, device="cuda"):
    scale = data.scale
    result = {}
    for split in ("val", "test", "train"):
        if split == "train" and pool == "shared":
            bank, _ = cap.unpack_bank(data.bank(), h, device)
            x = target_last(bank["x"])
            y = bank["x"][:, -1, :1] + bank["offset"]
            mask = bank["valid"]
            if not mask.any(1).all() or not torch.isfinite(y).all():
                raise ValueError("Invalid shared targets")
            result[split] = x, y, mask
            continue
        w = data.windows(split, h)
        inputs = encode_history(w.pop("curves_ah"), w.pop("capacity_ah"), scale)
        x = target_last(torch.as_tensor(inputs, device=device))
        if split == "train":
            y = (w["reference"] - scale.mean_[0]) / scale.scale_[0]
            result[split] = x, torch.as_tensor(y, device=device, dtype=torch.float32), None
        else:
            result[split] = x, w
    return result


@torch.no_grad()
def predict(net, x, scale):
    net.eval()
    z = torch.cat([net(part) for part in x.split(64)]).cpu().numpy()
    return (z * scale.scale_[0] + scale.mean_[0]).astype(np.float32)


def predict_history(folder, curves_ah, capacity_ah, device="cpu"):
    """Load an external control from its run folder, without training data or HF."""
    run = ref.read(folder / "run.json")
    cfg = run["config"]
    if cfg.get("input") != "paired_capacity" or run["model_sha256"] != ref.digest(folder / "model.pth"):
        raise ValueError("Invalid paired control checkpoint")
    scale = Scale(np.array([run["mean"]]), np.array([run["std"]]))
    x = encode_history(curves_ah, capacity_ah, scale)
    net = Forecast(cfg).to(device)
    net.load_state_dict(torch.load(folder / "model.pth", map_location="cpu", weights_only=True))
    return predict(net, target_last(torch.as_tensor(x, device=device)), scale)


def train(dest, cfg, data, scale, signature):
    record, weights = dest / "run.json", dest / "model.pth"
    if record.exists():
        run = ref.read(record)
        if (run["config"] != cfg or run["signature"] != signature
                or run["model_sha256"] != ref.digest(weights)):
            raise ValueError(f"Stale run in {dest}")
        if all((dest / f"{s}_predictions.npz").exists() for s in ("val", "test")):
            return
    dest.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    torch.manual_seed(cfg["seed"])
    net = Forecast(cfg).cuda()
    x, y, valid = data["train"]
    xv, wv = data["val"]
    count = y.numel() if valid is None else int(valid.sum())
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], fused=True)
    rng = torch.Generator().manual_seed(cfg["seed"])
    best, best_epoch, history = math.inf, 0, []
    for epoch in range(1, cfg["epochs"]+1):
        lr = cfg["lr"] * .5 * (1 + math.cos(math.pi * (epoch-1) / cfg["epochs"]))
        opt.param_groups[0]["lr"] = lr
        net.train()
        total = torch.zeros((), device=x.device)
        for idx in torch.randperm(len(x), generator=rng).cuda().split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            pred = net(x[idx])
            if valid is None:
                loss = nn.functional.mse_loss(pred, y[idx])
                n = pred.numel()
            else:
                mask = valid[idx]
                n = mask.sum()
                loss = ((pred - y[idx]).square() * mask).sum() / n
            loss.backward()
            opt.step()
            total += loss.detach() * n
        val = ref.errors(predict(net, xv, scale), wv["reference"])
        history.append(dict(epoch=epoch, lr=lr, train_mse=float(total/count), **val))
        if val["rmse"] < best:
            best, best_epoch = val["rmse"], epoch
            state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        elif epoch - best_epoch >= cfg["patience"]:
            break
    torch.save({k: v.cpu() for k, v in state.items()}, weights)
    net.load_state_dict(state)
    restored = Forecast(cfg).cuda()
    restored.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    result = dict(config=cfg, signature=signature, model_sha256=ref.digest(weights),
                  trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
                  train_windows=len(x), valid_pairs=count, best_epoch=best_epoch, history=history,
                  mean=float(scale.mean_[0]), std=float(scale.scale_[0]))
    for split in ("val", "test"):
        inputs, w = data[split]
        pred = predict(restored, inputs, scale)
        original = predict(net, inputs, scale)
        np.testing.assert_allclose(pred, original, rtol=0, atol=1e-6)
        if pred.shape != w["reference"].shape or not np.isfinite(pred).all():
            raise ValueError("Invalid forecast")
        np.savez_compressed(dest / f"{split}_predictions.npz", prediction=pred, **w)
        result[split] = dict(windows=len(pred), replay_max_abs=float(abs(pred-original).max()),
                             **ref.errors(pred, w["reference"]))
    assert abs(result["val"]["rmse"] - best) < 1e-6
    # Sensitivity check on validation only, leave the SOH history intact.
    zero = xv.clone()
    zero[:, :, :-1] = 0.
    result["val_curve_effect_pp"] = float(100 * abs(predict(restored, zero, scale)
                                                   - predict(restored, xv, scale)).mean())
    result["seconds"] = time.monotonic() - start
    ref.write(record, result)
    print(f"{dest.relative_to(OUT)} epoch {best_epoch}/{epoch} val {best:.5f} "
          f"test {result['test']['rmse']:.5f}/{result['test']['mae']:.5f} "
          f"{result['seconds']:.1f}s", flush=True)


def main(args):
    source = CapacityWindows(paired=True)
    signature = {f.name: ref.digest(f) for f in
                 (PAIRED_DATA, DATA_L50 / "processed/window_index.csv")}
    for pool in args.pools:
        for h in args.horizons:
            data = batches(source, h, pool)
            for name in args.models:
                for seed in args.seeds:
                    dest = directory(pool, name, h, seed)
                    train(dest, configuration(name, pool, h, seed), data, source.scale, signature)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    names = (*PROFILES, *EXTRA)
    parser.add_argument("--models", nargs="+", default=names, choices=names)
    parser.add_argument("--pools", nargs="+", default=POOLS, choices=POOLS)
    parser.add_argument("--horizons", type=int, nargs="+", default=ref.HS[::-1], choices=ref.HS)
    parser.add_argument("--seeds", type=int, nargs="+", default=ref.SEEDS)
    main(parser.parse_args())
