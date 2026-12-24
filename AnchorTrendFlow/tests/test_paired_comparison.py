"""Paired CALCE controls, including the actual history and label alignment."""
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

from anchortrendflow.data.capacity_windows import CapacityWindows, encode_history
from anchortrendflow.experiments import capacity as cap
from anchortrendflow.experiments import lead_memory as base
from anchortrendflow.paths import ROOT

with patch.object(sys, "path", [str(ROOT / "scripts/paired_baselines")] + sys.path):
    import train_baselines as runner
    from train_atf import strict_bank


class PairedComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = CapacityWindows(paired=True)
        cls.packed = cls.data.bank()

    def test_strict_context_and_labels(self):
        for h, count in zip(base.HORIZONS, (601, 297, 142, 54)):
            w = self.data.windows("train", h)
            bank, scale = cap.unpack_bank(strict_bank(self.packed, w), h, "cpu")
            self.assertEqual(bank["valid"].shape, (count, h))
            self.assertTrue(bank["valid"].all())
            x, y, mask = runner.batches(self.data, h, "complete", "cpu")["train"]
            self.assertIsNone(mask)
            self.assertTrue(torch.equal(bank["x"], x.roll(1, dims=2)))
            torch.testing.assert_close(y, bank["offset"] + bank["x"][:, -1, :1], rtol=0, atol=1e-6)
            np.testing.assert_allclose(y.numpy()*scale.scale_[0]+scale.mean_[0], w["reference"], atol=1e-7)

    def test_shared_context_and_mask(self):
        for h in base.HORIZONS:
            bank, _ = cap.unpack_bank(self.packed, h, "cpu")
            x, y, valid = runner.batches(self.data, h, "shared", "cpu")["train"]
            self.assertTrue(torch.equal(bank["x"], x.roll(1, dims=2)))
            self.assertTrue(torch.equal(valid, bank["valid"]))
            self.assertTrue(torch.equal(y, bank["offset"] + bank["x"][:, -1, :1]))
            self.assertTrue(valid.any(1).all() and valid.any(0).all())
            with patch.object(base, "build_bank", side_effect=AssertionError("Unexpected HF bank")):
                cfg = dict(support_prior=True, encoder="capacity", horizon=h)
                coef = base.relative_penalty(cfg, torch.ones(h), valid)
                torch.testing.assert_close(coef, valid.sum(0).max()/valid.sum(0))

    def test_curve_channels_and_target(self):
        w = self.data.windows("val", 10)
        x = torch.from_numpy(encode_history(w["curves_ah"][:3], w["capacity_ah"][:3], self.data.scale))
        inputs = runner.target_last(x)
        self.assertTrue(torch.equal(inputs[:, 9, :-1], torch.zeros(3, 200)))
        self.assertTrue(torch.equal(inputs[:, :, -1], x[:, :, 0]))
        self.assertRaises(ValueError, runner.target_last, x[:, :, :9])
        torch.manual_seed(10)
        net = runner.Forecast(runner.configuration("DLinear+Mix", "complete", 10, 0)).eval()
        zero = inputs.clone()
        zero[:, :, :-1] = 0
        self.assertTrue(torch.equal(net(inputs), net(zero)))
        net(inputs).square().mean().backward()
        self.assertGreater(float(net.mix.weight.grad.abs().max()), 0)
        with torch.no_grad():
            net.mix.weight.fill_(.01)
        self.assertFalse(torch.equal(net(inputs), net(zero)))


if __name__ == "__main__":
    unittest.main()
