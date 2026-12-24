"""Check the isolated forecast implementation against the local THUML classes."""
import ast
import hashlib
import json
import math
import os
import unittest
from math import sqrt
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from anchortrendflow.models import patchtst
from anchortrendflow.paths import HF_RESULTS


def original_model():
    # Compile only the trusted forecast classes. Other models import unrelated dependencies.
    provenance = json.loads((HF_RESULTS / "patchtst/source.json").read_text())
    root = Path(os.getenv("PATCHTST_SOURCE", provenance["root"]))
    if not root.is_dir():
        raise unittest.SkipTest("Local Time-Series-Library not available")
    env = dict(torch=torch, nn=nn, F=F, np=np, math=math, sqrt=sqrt)
    for name, classes in provenance["classes"].items():
        source = (root / name).read_bytes()
        if hashlib.sha256(source).hexdigest() != provenance["files"][name]:
            raise ValueError(f"Upstream code changed in {name}")
        tree = ast.parse(source)
        tree.body = [c for c in tree.body if isinstance(c, ast.ClassDef) and c.name in classes]
        exec(compile(tree, str(root / name), "exec"), env)
    return env["Model"]


class PatchTSTTests(unittest.TestCase):
    def test_original_forward_and_gradients(self):
        original = original_model()
        for h in (10, 20, 30, 40):
            torch.manual_seed(h)
            cfg = SimpleNamespace(task_name="long_term_forecast", seq_len=50, pred_len=h, enc_in=9,
                                  factor=1, d_model=32, n_heads=4, e_layers=2, d_ff=128,
                                  activation="gelu", dropout=.1)
            a, b = original(cfg), patchtst.Model(cfg)
            b.load_state_dict(a.state_dict(), strict=True)
            x = torch.randn(3, 50, 9)
            for training in (True, False):
                outputs, grads = [], []
                for model in [a, b]:
                    model.train(training)
                    model.zero_grad()
                    torch.manual_seed(h + 1)
                    out = model(x, None, None, None)
                    self.assertEqual(tuple(out.shape), (3, h, 9))
                    out[:, :, -1].square().mean().backward()
                    outputs.append(out)
                    grads.append([p.grad for p in model.parameters()])
                torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)
                torch.testing.assert_close(grads[0], grads[1], atol=0, rtol=0)

    def test_channel_independence(self):
        cfg = SimpleNamespace(task_name="long_term_forecast", seq_len=50, pred_len=20, enc_in=9,
                              factor=1, d_model=32, n_heads=4, e_layers=2, d_ff=128,
                              activation="gelu", dropout=.1)
        model = patchtst.Model(cfg, patch_len=8, stride=4).eval()
        x = torch.randn(5, 50, 9)
        before = model(x)
        x[:, :, :-1] *= -1.
        torch.testing.assert_close(before[..., -1], model(x)[..., -1], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
