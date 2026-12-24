"""Recalculate paired comparisons after checking identity of all forecast targets."""
import csv

from anchortrendflow.paths import DATA_L16, RESULTS_L16
import numpy as np
import torch

from anchortrendflow.training import load_windows
from anchortrendflow.pair_transport import PairTransport


def summarize():
    output = []
    runs = RESULTS_L16 / "runs"
    for split in ("val", "test"):
        ds, x, _, actual, ids, origins, cycles = load_windows(DATA_L16, split, 20)
        history = torch.from_numpy(x)
        for seed in range(3):
            def add(label, forecast):
                e = (forecast - actual) * 100
                output.append((split, seed, label, float(np.sqrt(np.mean(e**2))), float(np.mean(abs(e)))))
            for label, directory in (
                ("1+2", f"calce_offset_only_L16_H20_seed{seed}_epoch500"),
                ("horizon", f"calce_offset_horizon_L16_H20_seed{seed}_epoch500"),
                ("previous_flow", f"local_transport_seed{seed}"),
                ("pair_10_draws", f"paired_bounded_seed{seed}"),
            ):
                with np.load(runs / directory / f"{split}_predictions.npz") as data:
                    for key, expected in zip(("battery_id","origin_cycle","target_cycles","reference"),
                                             (ids, origins, cycles, actual)):
                        np.testing.assert_array_equal(data[key], expected)
                    add(label, np.median(data["samples"], axis=0))
                    if label == "pair_10_draws":
                        add("pair_exact_median", data["analytic_median"])
                        add("matched_reference", data["neighbor_prediction"])
            state = torch.load(runs / f"paired_bounded_seed{seed}/model.pth", map_location="cpu",weights_only=True)
            model = PairTransport(len(state["bank"]))
            model.load_state_dict(state)
            def raw(offset):
                return (offset.numpy() + x[:, -1:, 0]) * ds.scaler.scale_[0] + ds.scaler.mean_[0]
            ind, weights, diff = model.neighbors(history, 3)
            before_gate = (weights.unsqueeze(-1) * (model.offset[ind] + diff @ model.jacobian)).sum(1)
            add("fixed_linear_drift", raw(before_gate))
            bank_soh = model.bank[:, :, 0]
            q = history[:, :, 0]
            d = ((q - q.mean(1,keepdim=True))[:, None] - (bank_soh - bank_soh.mean(1,keepdim=True))).square().mean(-1)
            near, ind = d.topk(3, largest=False)
            weights = (near + 1e-6).reciprocal()
            add("original_knn", raw(((weights / weights.sum(1,keepdim=True)).unsqueeze(-1)*model.offset[ind]).sum(1)))
    with (RESULTS_L16 / "tables/calce_pair_transport.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("split","seed","model","rmse_pp","mae_pp"))
        writer.writerows(output)
    for split in ("val","test"):
        for name in dict.fromkeys(row[2] for row in output):
            scores = [row[-2:] for row in output if row[0]==split and row[2]==name]
            print(split,name,np.round(np.mean(scores, axis=0),4),np.round(scores,4).tolist())


if __name__ == "__main__":
    summarize()
