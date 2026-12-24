"""Train partial-target AnchorTrendFlow variants on the frozen shared pool."""
from run_innovation_flow import OUT as PREV, HS, SEEDS, base, config as prior_config
from evaluate_innovation_flow import check_bank, digest, read

OUT = PREV.parent / "masked_flow"
ORIGINAL = "pyramid_local"
CANDIDATES = ("masked", "balanced", "sparse_prior")
VARIANTS = (*CANDIDATES, "steps_control")


def config(name, h, seed):
    if name not in VARIANTS:
        raise ValueError(name)
    prior = prior_config(ORIGINAL, h, seed)
    if name == "steps_control":
        size = len(base.build_bank(h, "shared")["x"])
        return dict(prior, supervision="complete", samples_per_epoch=size)
    if name == "sparse_prior":
        return dict(prior, supervision="masked", support_prior=True)
    return dict(prior, supervision=name)


def directory(name, h, seed):
    return OUT / "runs" / name / f"H{h}_seed{seed}"


def verify_inputs():
    lock = read(PREV / "selection.json")
    if lock["selected"] != ORIGINAL:
        raise ValueError("Unexpected prior model")
    for key, sha in lock["data"].items():
        assert digest(base.DATA_L50 / key) == sha
    for h in HS:
        check_bank(h, "shared")
        bank = base.build_bank(h, "shared")
        mask = bank["valid"]
        assert mask.all(1).sum() == len(base.windows("train", h)[1])
        assert mask.any(1).all() and mask.any(0).all()
        for seed in SEEDS:
            old = read(PREV / "runs" / ORIGINAL / f"H{h}_seed{seed}/run.json")
            assert old["config"] == prior_config(ORIGINAL, h, seed)
            # DLinear, iTransformer, TimeMixer and PatchTST used this same bank.
            shared = PREV.parent / "tslib"
            others = read(shared / "selection.json")["selected"]
            paths = [shared / "shared" / model / profile for model, profile in others.items()]
            paths.append(PREV / "patchtst_shared")
            for path in paths:
                run = read(path / f"H{h}_seed{seed}/run.json")
                assert run["config"]["bank_sha256"] == digest(PREV / "banks" / f"shared_H{h}.pth")
                assert run["train_windows"] == len(mask) and run["valid_targets"] == int(mask.sum())
        print(f"H{h}: {len(mask)} origins, {int(mask.sum())} targets", flush=True)


def train():
    verify_inputs()
    for name in VARIANTS:
        for seed in SEEDS:
            for h in reversed(HS):
                base.run(config(name, h, seed), output_root=OUT, run_name=name)


if __name__ == "__main__":
    train()
