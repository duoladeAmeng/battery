"""Forecast configurations, model wrapper and scoring shared by CALCE controls."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
from torch import nn

from anchortrendflow.models.tslib import DLinear, iTransformer, TimeMixer

HS = (10, 20, 30, 40)
SEEDS = (0, 1, 2)
# width, heads, encoder depth, d_ff, patch length, stride, lr
PATCH_GRID = {
    "tslib": (512, 8, 2, 2048, 16, 8, 1e-4),
    "compact": (32, 4, 2, 128, 16, 8, 1e-3),
    "short": (32, 4, 2, 128, 8, 4, 1e-3),
    "medium": (64, 4, 2, 256, 16, 8, 5e-4),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def patch_config(name, h, seed, mode="MS"):
    width, heads, depth, ff, patch, stride, lr = PATCH_GRID[name]
    default = name == "tslib"
    return dict(task_name="long_term_forecast", seq_len=50, pred_len=h, enc_in=9 if mode == "MS" else 1,
                features=mode, target="SOH", d_model=width, n_heads=heads, e_layers=depth, d_ff=ff,
                patch_len=patch, stride=stride, factor=1, dropout=.1, activation="gelu", seed=seed,
                batch_size=32, lr=lr, epochs=10 if default else 100, patience=3 if default else 15,
                schedule="type1" if default else "cosine", optimizer="Adam", loss="MSE")


def errors(pred, truth):
    err = (pred.astype(np.float64) - truth) * 100
    return dict(rmse=float(np.mean(err**2)**.5), mae=float(np.abs(err).mean()), bias=float(err.mean()))


MODELS = dict(DLinear=DLinear, iTransformer=iTransformer, TimeMixer=TimeMixer)
TS_GRID = {
    "DLinear": {f"avg{k}_{lr:g}": dict(moving_avg=k, lr=lr)
                for k in (7, 25) for lr in (.001, .005)},
    "iTransformer": {
        "small": dict(d_model=32, d_ff=128, lr=.001, e_layers=1),
        "compact": dict(d_model=32, d_ff=128, lr=.001),
        "medium": dict(d_model=64, d_ff=256, lr=.0005),
        "wide": dict(d_model=128, d_ff=512, lr=.0001, n_heads=8),
    },
    "TimeMixer": {f"{mode}_{levels}": dict(channel_independence=ci, down_sampling_layers=levels,
                                             d_model=width, d_ff=width*2, lr=lr)
                  for mode, ci in (("independent", 1), ("mixed", 0))
                  for levels, width, lr in ((1, 16, .001), (2, 32, .0005))},
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def tslib_config(model, profile, h, seed):
    cfg = patch_config("medium", h, seed)
    del cfg["patch_len"], cfg["stride"]
    cfg.update(model=model, profile=profile, label_len=0, c_out=9)
    if model != "DLinear":
        cfg.update(embed="timeF", freq="h")
    else:
        for key in ("d_model", "d_ff", "e_layers", "n_heads", "dropout", "factor", "activation"):
            del cfg[key]
    if model == "TimeMixer":
        cfg.update(moving_avg=25, use_norm=1, down_sampling_method="avg", down_sampling_window=2,
                   decomp_method="moving_avg")
    cfg.update(TS_GRID[model][profile])
    return cfg


class Forecast(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.net = MODELS[cfg["model"]].Model(SimpleNamespace(**cfg))

    def forward(self, x):
        return self.net(x, None, None, None)
