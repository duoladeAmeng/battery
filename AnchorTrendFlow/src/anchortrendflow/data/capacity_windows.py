"""Matched CALCE L50 windows and a compact, training-only discharge reference bank."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

from anchortrendflow.data.capacity import (CC_GRID, CV_GRID, DATA, GRID, LENGTH,
                                           NOMINAL_AH, PAIRED_DATA, REFERENCE)
from anchortrendflow.paths import DATA_L50


class Scale(NamedTuple):
    mean_: np.ndarray
    scale_: np.ndarray


def encode_history(curves_ah, capacity_ah, scale):
    """Pack the normalized SOH prefix and the local delta-Q matrix, in that order."""
    curves = np.asarray(curves_ah, dtype=np.float64)
    total = np.asarray(capacity_ah, dtype=np.float64)
    if (curves.ndim != 3 or curves.shape[1] != LENGTH or curves.shape[2] not in (100, 200)
            or not len(curves) or total.shape != curves.shape[:2]):
        raise ValueError("Expected capacity [B,50,100] or [B,50,200] and total discharge [B,50] in Ah")
    parts = np.split(curves, [100, 150], axis=-1) if curves.shape[-1] == 200 else [curves]
    if (not np.isfinite(curves).all() or not np.isfinite(total).all() or np.any(total <= 0)
            or np.any(curves < 0) or np.any(parts[0] > total[..., None] + 1e-6)
            or any(np.any(np.diff(p, axis=-1) < -1e-6) for p in parts)):
        raise ValueError("Expected finite nondecreasing capacity on each phase grid")
    x = np.empty((*total.shape, 1 + curves.shape[-1]), np.float32)
    x[..., 0] = (total / NOMINAL_AH - scale.mean_[0]) / scale.scale_[0]
    x[..., 1:] = (curves - curves[:, REFERENCE:REFERENCE+1]) / (NOMINAL_AH * scale.scale_[0])
    return x


class CapacityWindows:
    """Reuse only the benchmark's window identities. Compute all inputs from discharges."""

    def __init__(self, *, paired=False):
        with np.load(PAIRED_DATA if paired else DATA, allow_pickle=False) as archive:
            d = self.data = dict(archive)
        np.testing.assert_array_equal(d["grid"], GRID)
        if paired:
            np.testing.assert_array_equal(d["cc_grid"], CC_GRID)
            np.testing.assert_array_equal(d["cv_grid"], CV_GRID)
        self.index = pd.read_csv(DATA_L50 / "processed/window_index.csv",
                                 usecols=["split", "H", "battery_id", "origin_cycle"])
        keys = pd.MultiIndex.from_arrays([d["battery"], d["cycle"]])
        pos = keys.get_indexer(pd.MultiIndex.from_frame(self.index[["battery_id", "origin_cycle"]]))
        if (pos < 0).any() or not np.array_equal(d["split"][pos], self.index.split):
            raise ValueError("Window origins do not match the CALCE split")
        self.index["row"] = pos
        train = self.index[self.index.split == "train"]
        fit = np.unique(train.row.to_numpy()[:, None] + np.arange(1-LENGTH, 1))
        src = d["source"][fit]
        if (src < 0).any() or not np.all(d["split"][src] == "train"):
            raise ValueError("Invalid training history for SOH normalization")
        soh = d["capacity_ah"][src] / NOMINAL_AH
        self.scale = Scale(np.array([soh.mean()]), np.array([soh.std()]))
        self.fit_count = len(fit)

    def windows(self, split, horizon):
        d = self.data
        rows = self.index[(self.index.split == split) & (self.index.H == horizon)]
        origin = rows.row.to_numpy()
        hist = origin[:, None] + np.arange(1-LENGTH, 1)
        src = d["source"][hist]
        target = origin[:, None] + np.arange(1, horizon+1)
        ids = d["battery"][origin]
        if (not len(rows) or hist.min() < 0 or (src < 0).any() or (src > hist).any()
                or not np.all(d["battery"][src] == ids[:, None])
                or not np.all(d["battery"][target] == ids[:, None])
                or not d["valid"][origin].all() or not d["valid"][target].all()):
            raise ValueError(f"Invalid history, anchor or target in {split} H{horizon}")
        return dict(curves_ah=d["curves_ah"][src], capacity_ah=d["capacity_ah"][src],
                    reference=d["capacity_ah"][target] / NOMINAL_AH, battery_id=ids,
                    origin_cycle=d["cycle"][origin], target_cycles=d["cycle"][target])

    def bank(self):
        """Allow each lead only at measured, same-session training targets seen in L50."""
        d = self.data
        train = self.index[self.index.split == "train"]
        seen = np.zeros(len(d["valid"]), dtype=bool)
        for h, rows in train.groupby("H"):
            seen[rows.row.to_numpy()[:, None] + np.arange(1, h+1)] = True
        if not (d["split"][seen] == "train").all() or not d["valid"][seen].all():
            raise ValueError("Unexpected target in training union")
        j = np.flatnonzero((d["split"] == "train") & d["valid"] & (d["cycle"] >= LENGTH))
        src = d["source"][j[:, None] + np.arange(1-LENGTH, 1)]
        t = j[:, None] + np.arange(1, 41)
        ok = (t < len(seen))
        t = t.clip(max=len(seen)-1)
        ok &= seen[t] & (d["segment"][t] == d["segment"][j, None])
        keep = (src >= 0).all(1) & ok.any(1)
        j, src, t, ok = j[keep], src[keep], t[keep], ok[keep]
        if not np.all(d["battery"][src] == d["battery"][j, None]):
            raise ValueError("Cross-cell history in reference bank")
        # Store each observed training cycle once, even when windows overlap.
        unique, inverse = np.unique(src.ravel(), return_inverse=True)
        offset = (d["capacity_ah"][t] - d["capacity_ah"][j, None]) / (NOMINAL_AH * self.scale.scale_[0])
        grids = {k: d[k] for k in ("cc_grid", "cv_grid") if k in d}
        return dict(curves=d["curves_ah"][unique], totals=d["capacity_ah"][unique], **grids,
                    rows=inverse.reshape(src.shape), grid=GRID, mean=self.scale.mean_, std=self.scale.scale_,
                    valid=ok, offset=np.where(ok, offset, 0.).astype(np.float32),
                    battery=d["battery"][j], origin=d["cycle"][j])
