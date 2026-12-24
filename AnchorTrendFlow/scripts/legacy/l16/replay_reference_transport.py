"""Replay saved 1+2 DiT draws with the frozen reference transport readout."""
import argparse
import json

from anchortrendflow.paths import DATA_L16, RESULTS_L16
import numpy as np
import torch

from anchortrendflow.training import load_windows, metrics
from anchortrendflow.reference_transport import ReferenceTransport


def replay(split):
    ds, x, y, _, train_ids, *_ = load_windows(DATA_L16, "train", 20)
    scale = ds.scaler.scale_[0]
    model = ReferenceTransport(torch.from_numpy(x), torch.from_numpy(y-x[:,-1:,0]),scale)
    _, x, _, raw, ids, origins, cycles = load_windows(DATA_L16,split,20)
    assert set(ids).isdisjoint(train_ids)
    anchor = (x[:,-1:,0]*scale + ds.scaler.mean_[0]).astype("float32")
    for seed in range(3):
        source = RESULTS_L16 / f"runs/calce_offset_only_L16_H20_seed{seed}_epoch500"
        output = RESULTS_L16 / f"runs/reference_shift_seed{seed}"
        output.mkdir(parents=True,exist_ok=True)
        with np.load(source / f"{split}_predictions.npz") as data:
            for key,expected in zip(("battery_id","origin_cycle","target_cycles","reference"),(ids,origins,cycles,raw)):
                np.testing.assert_array_equal(data[key],expected)
            offsets = ((data["samples"] - anchor) / scale).astype("float32")
        samples, ref, gain = model(torch.from_numpy(x),torch.from_numpy(offsets))
        samples = (samples.numpy()*scale+anchor).astype("float32")
        ref = (ref.numpy()*scale+anchor).astype("float32")
        result = metrics(samples,raw,anchor[:,0])
        control = metrics(ref[None],raw,anchor[:,0])
        constant = ref + 0.1 * (offsets * scale + anchor - ref)
        fixed = metrics(constant, raw, anchor[:,0])
        record = dict(constant_gain_metrics=fixed, backbone=source.name,seed=seed,epochs=500,draws=10,split=split,metrics=result,
                      fixed_reference_metrics=control,mean_gain=float(gain.mean()))
        (output/f"{split}.json").write_text(json.dumps(record,indent=2))
        np.savez_compressed(output/f"{split}_predictions.npz", samples=samples,reference=raw,
                            origin_cycle=origins,battery_id=ids,target_cycles=cycles)
        print(split,seed,result["soh_rmse_percentage_points"],result["soh_mae_percentage_points"],
              control["soh_rmse_percentage_points"],control["soh_mae_percentage_points"])


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=("val","test"),required=True)
    replay(p.parse_args().split)
