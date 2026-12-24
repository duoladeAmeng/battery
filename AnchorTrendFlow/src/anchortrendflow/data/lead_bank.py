"""Training-only reference banks for the CALCE L50 experiment."""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd
import torch

from anchortrendflow.data.preprocess import FEATURES
from anchortrendflow.paths import DATA_L50
from anchortrendflow.training import load_windows

TRAIN_IDS = ("CS2_35", "CS2_36")


@lru_cache(None)
def windows(split, horizon):
    data = load_windows(DATA_L50, split, horizon)
    expected = {"train": set(TRAIN_IDS), "val": {"CS2_37"}, "test": {"CS2_38"}}
    if set(data[4]) != expected[split]:
        raise ValueError("Unexpected battery split")
    return data


def encode_ids(names):
    return torch.tensor([TRAIN_IDS.index(name) for name in names])


@lru_cache(None)
def build_bank(horizon, scope):
    source, x, y, _, names, origins, _ = windows("train", horizon)
    if scope == "strict":
        return dict(x=torch.from_numpy(x), offset=torch.from_numpy(y - x[:, -1:, 0]),
                    valid=torch.ones_like(torch.from_numpy(y), dtype=torch.bool),
                    ids=encode_ids(names), origin=torch.from_numpy(origins))
    if scope != "shared":
        raise ValueError(scope)

    # Only use target cycles already supervised by the original four training sets.
    index = pd.read_csv(DATA_L50 / "processed/window_index.csv")
    index = index.loc[index.split == "train"]
    banks = []
    for battery in TRAIN_IDS:
        d = source.clean.loc[battery]
        labels = source.labels.loc[battery]
        cycles = d.index.to_numpy()
        assert labels.index.equals(d.index) and np.all(np.diff(cycles) == 1)
        assert (labels.split == "train").all() and (d.split == "train").all()
        rows = index.loc[index.battery_id == battery]
        seen = {c for targets in rows.target_cycles for c in json.loads(targets)}
        valid = labels.label_valid.to_numpy()
        measured = labels.SOH_raw.to_numpy()
        x = source.scaler.transform(d[FEATURES].to_numpy()).astype("float32")
        j = np.arange(49, len(d) - 1)
        histories = x[j[:, None] + np.arange(-49, 1)]
        i = j[:, None] + np.arange(1, horizon + 1)
        inside = i < len(d)
        i = i.clip(max=len(d) - 1)
        seg = d.segment.to_numpy()
        ok = inside & valid[i] & np.isin(cycles, list(seen))[i] & (seg[j, None] == seg[i])
        keep = valid[j] & np.isfinite(histories).all((1, 2)) & ok.any(1)
        offset = np.where(ok, (measured[i] - measured[j, None]) / source.scaler.scale_[0], 0.)
        banks.append(dict(x=torch.from_numpy(histories[keep]), valid=torch.from_numpy(ok[keep]),
                          offset=torch.from_numpy(offset[keep]).float(),
                          ids=encode_ids([battery] * int(keep.sum())), origin=torch.from_numpy(cycles[j[keep]])))
    bank = {k: torch.cat([b[k] for b in banks]) for k in banks[0]}
    assert torch.isfinite(bank["offset"]).all()
    return bank
