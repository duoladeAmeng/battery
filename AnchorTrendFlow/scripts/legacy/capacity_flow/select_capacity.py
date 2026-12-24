"""Choose a shared retrieval setting using reference centers on CS2_37 only."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from anchortrendflow.data.capacity_windows import CapacityWindows, encode_history
from anchortrendflow.experiments import capacity as cap
from anchortrendflow.experiments.lead_memory import HORIZONS, metrics, write_json
from anchortrendflow.models.lead_memory import InnovationMemory


@torch.inference_mode()
def select(output, device):
    data = CapacityWindows()
    packed = data.bank()
    results = []
    # All candidates encode the entire grid in the CNN. Tune only the reference search.
    bands = [(0, 100), (0, 50), (50, 100)] + [(i, i+20) for i in range(0, 100, 20)]
    for h in HORIZONS:
        bank, scale = cap.unpack_bank(packed, h, device)
        val = data.windows("val", h)
        x = encode_history(val["curves_ah"], val["capacity_ah"], scale)
        for start, stop in bands:
            cfg = cap.config(h, 0, 100, start, stop)
            refs = cap.references(cfg, x, bank)
            for temperature in (12., 24., 48.):
                for anchor in (.55, .65, .75, .85):
                    memory = InnovationMemory(len(cfg["scales"]), temperature, anchor)
                    drift, mismatch, _, _ = memory(None, refs).unbind(-1)
                    pred = x[:, -1:, 0] + (drift + .5*mismatch).cpu().numpy()
                    scores = metrics(pred * scale.scale_[0] + scale.mean_[0], val["reference"])
                    results.append(dict(start=start, stop=stop, temperature=temperature,
                                        anchor=anchor, H=h, **scores))
    table = pd.DataFrame(results)
    cols = ["start", "stop", "temperature", "anchor"]
    ranking = table.groupby(cols, as_index=False)[["rmse", "mae"]].mean().sort_values(["rmse", "mae"])
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "validation_centers.csv", index=False)
    ranking.to_csv(output / "ranking.csv", index=False)
    print(ranking.head(10).to_string(index=False))
    write_json(output / "selection.json", ranking[cols].head(1).to_dict("records")[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=cap.OUT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    select(args.output, args.device)
