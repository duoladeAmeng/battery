"""Compare the three embedded forecasters with classes from the user's trusted TSLib."""
import ast
import hashlib
import json
import math
import os
from math import sqrt
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from anchortrendflow.models.tslib import DLinear, TimeMixer, iTransformer
from anchortrendflow.paths import HF_RESULTS


def upstream(name):
    manifest = json.loads((HF_RESULTS / "tslib/source.json").read_text(encoding="utf-8"))
    root = Path(os.getenv("TSLIB_SOURCE", manifest["root"]))
    if not root.is_dir():
        raise unittest.SkipTest("Trusted local Time-Series-Library unavailable")
    env = dict(torch=torch, nn=nn, F=F, math=math, sqrt=sqrt, np=np)
    for rel, sha in manifest["files"].items():
        if rel.startswith("models/") and rel != f"models/{name}.py":
            continue
        path = root / rel
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != sha:
            raise ValueError(f"Upstream changed: {path}")
        allowed = manifest["classes"].get(rel[:-3])
        tree = ast.parse(source)
        tree.body = [c for c in tree.body if isinstance(c, ast.ClassDef)
                     and (allowed is None or c.name in allowed)]
        exec(compile(tree, str(path), "exec"), env)
    return env["Model"]


class TSLibChecks(unittest.TestCase):
    def test_library_equivalence(self):
        for module, ci in ((DLinear, 0), (iTransformer, 0), (TimeMixer, 1), (TimeMixer, 0)):
            name = module.__name__.split(".")[-1]
            source = upstream(name)
            for h in (10, 20, 30, 40):
                with self.subTest(model=name, independent=ci, horizon=h):
                    torch.manual_seed(h)
                    cfg = SimpleNamespace(task_name="long_term_forecast", seq_len=50, pred_len=h,
                                          label_len=0, enc_in=9, c_out=9, factor=1, dropout=.1,
                                          embed="timeF", freq="h", moving_avg=25,
                                          n_heads=4, activation="gelu", d_model=32, d_ff=64,
                                          e_layers=2, down_sampling_method="avg", use_norm=1,
                                          decomp_method="moving_avg", down_sampling_window=2,
                                          down_sampling_layers=2, channel_independence=ci)
                    a, b = source(cfg), module.Model(cfg)
                    b.load_state_dict(a.state_dict(), strict=True)
                    x = torch.randn(3, 50, 9)
                    for training in (True, False):
                        values = []
                        for model in (a,b):
                            model.train(training)
                            model.zero_grad()
                            torch.manual_seed(343)
                            y = model(x, None, None, None)
                            self.assertEqual(tuple(y.shape), (3, h, 9))
                            y[:, :, -1].square().mean().backward()
                            values.append((y.detach(), [p.grad for p in model.parameters()]))
                        torch.testing.assert_close(*values, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
