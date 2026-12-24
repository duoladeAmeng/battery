"""Fit a pair-conditioned flow on CALCE, or evaluate its frozen weights."""
import argparse
import json
from pathlib import Path

from anchortrendflow.paths import DATA_L16
import numpy as np
import torch

from anchortrendflow.pair_transport import PairTransport
from anchortrendflow.reference_attention import ReferenceAttention
from anchortrendflow.training import load_windows, metrics


def run(args):
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    ds, x, y, _, ids, *_ = load_windows(args.data_root, "train", args.horizon)
    model = PairTransport(len(x), x.shape[1], args.horizon, args.gate_range).to(device)
    if args.readout:
        model = ReferenceAttention(len(x), x.shape[1], args.horizon).to(device)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    weights = output / "model.pth"
    record_path = output / "run.json"
    if args.test_only:
        record = json.loads(record_path.read_text())
        if (record["seed"], record["future_length"], record["draws"]) != (args.seed, args.horizon, args.draws):
            raise ValueError("Evaluation arguments differ from saved run")
        state = torch.load(weights, map_location=device, weights_only=True)
        if not args.readout and "gate_range" not in state:
            # Initial pilot used a fixed 0.5 bound before it became a buffer.
            state["gate_range"] = torch.tensor(0.5, device=device)
        model.load_state_dict(state)
        split = "test"
    else:
        if weights.exists():
            raise FileExistsError(weights)
        history = torch.from_numpy(x).to(device)
        offset = torch.from_numpy(y - x[:, -1:, 0]).to(device)
        battery = torch.from_numpy(np.unique(ids, return_inverse=True)[1]).to(device)
        if args.readout:
            model.bank.copy_(history)
            model.offset.copy_(offset)
            index, weight, diff = model.candidates(history, battery[:,None] != battery)
        else:
            index, weight, diff = model.fit_bank(history, offset, battery)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
        for epoch in range(args.epochs):
            for rows in torch.randperm(len(x), device=device).split(args.batch_size):
                if args.readout:
                    predicted, correction = model(history[rows], index[rows], weight[rows], diff[rows])
                    loss = (predicted-offset[rows]).square().mean() + 0.001 * correction.square().mean()
                else:
                    loss = model.flow_loss(history[rows], offset[rows], index[rows], weight[rows], diff[rows])
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite flow loss")
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            scheduler.step()
        torch.save(model.state_dict(), weights)
        record = dict(model=type(model).__name__, flow_source="reference_attention" if args.readout else "paired", encoder="multiscale_trend",
                      target_mode="delta", gate_range=args.gate_range, horizon_conditioning=False, seed=args.seed,
                      train_batteries=sorted(set(ids)), epochs=args.epochs, draws=args.draws,
                      future_length=args.horizon, history_length=x.shape[1], metrics={})
        split = "val"
    ds, x, _, raw, ids_eval, origins, targets = load_windows(args.data_root, split, args.horizon)
    assert set(ids_eval).isdisjoint(ids)
    model.eval()
    generator = torch.Generator(device=device).manual_seed(10000 + args.seed)
    with torch.inference_mode():
        history = torch.from_numpy(x).to(device)
        if args.readout:
            index, logits, evidence = model.candidates(history)
            loc, _ = model(history,index,logits,evidence)
            ref = (logits.softmax(1).unsqueeze(-1)*model.offset[index]).sum(1)
            samples = loc.unsqueeze(0)
        else:
            samples, ref, loc = model.forecast(history, args.draws, generator)
    anchor = x[:, -1:, 0] * ds.scaler.scale_[0] + ds.scaler.mean_[0]
    def restore(z):
        return (z.cpu().numpy() * ds.scaler.scale_[0] + anchor).astype(np.float32)
    samples, ref, loc = map(restore, (samples, ref, loc))
    record["sample_count"] = len(samples)
    record["metrics"][split] = metrics(samples, raw, anchor[:, 0])
    record.setdefault("reference_metrics", {})[split] = metrics(ref[None], raw, anchor[:, 0])
    record.setdefault("analytic_median_metrics", {})[split] = metrics(loc[None], raw, anchor[:, 0])
    np.savez_compressed(output / f"{split}_predictions.npz", samples=samples, reference=raw,
                        neighbor_prediction=ref, analytic_median=loc, battery_id=ids_eval,
                        origin_cycle=origins, target_cycles=targets)
    record_path.write_text(json.dumps(record, indent=2))
    print(split, args.seed, [(k, round(record[k][split]["soh_rmse_percentage_points"],4),
                              round(record[k][split]["soh_mae_percentage_points"],4))
                             for k in ("metrics","reference_metrics","analytic_median_metrics")])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=DATA_L16)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--horizon", type=int, choices=(10,20), default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--draws", type=int, default=10)
    p.add_argument("--readout", action="store_true")
    p.add_argument("--gate-range", type=float, default=0.1)
    p.add_argument("--test-only", action="store_true")
    run(p.parse_args())
