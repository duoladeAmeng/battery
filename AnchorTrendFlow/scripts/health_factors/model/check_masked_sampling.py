"""Paired Monte Carlo sensitivity analysis of frozen forecasts. No model selection."""
import numpy as np
import pandas as pd
import torch

from evaluate_masked_flow import OUT, TABLE, HS, SEEDS, read, digest, base, lock_selection
from summarize_masked_flow import location
from summarize_innovation_flow import score


@torch.inference_mode()
def main():
    winner = lock_selection()
    rounds = 10
    rows = []
    for h in HS:
        source, x, _, actual, _, origins, _ = base.windows("test", h)
        common = np.isin(origins, base.windows("test", 40)[5])
        for seed in SEEDS:
            # Noise for each horizon/seed pair is shared across all methods.
            noise_seed = 100000 + h*100 + seed
            for name in ("previous", winner, "steps_control"):
                folder = location(name, h, seed)
                cfg = read(folder / "run.json")["config"]
                assert digest(folder / "model.pth") == read(folder / "evaluation.json")["model_sha256"]
                assert cfg["draws"] == 10
                model = base.make_model(cfg)
                model.load_state_dict(torch.load(folder / "model.pth", map_location=base.DEVICE,
                                                 weights_only=True))
                # sample_paths offsets cfg['seed'] by 50000. Change the noise stream only.
                draws = dict(cfg, draws=10*rounds, seed=noise_seed-50000)
                samples, _ = base.sample_paths(model, draws, x, base.memory(cfg, "test"), source.scaler)
                for i, group in enumerate(np.split(samples, rounds)):
                    values, _ = score(group, actual, common)
                    rows.append(dict(method=name, H=h, seed=seed, noise_seed=noise_seed, repeat=i, **values))
        print("Completed H", h, flush=True)
    data = pd.DataFrame(rows)
    data.to_csv(TABLE / "sampling_by_seed.csv", index=False)
    agg = data.drop(columns=["seed","noise_seed","H"]).groupby(["method","repeat"]).mean()
    agg.to_csv(TABLE / "sampling_repeats.csv")
    print(agg.groupby(level="method")[["rmse","mae","coverage","crps_pp"]].mean().round(6))
    print("Lower than previous in these numbers of repeats:")
    print((agg.loc[winner] < agg.loc["previous"])[["rmse","mae","crps_pp"]].sum())


if __name__ == "__main__":
    main()
