"""Discharge parsing, causal history construction and independent capacity inference."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from anchortrendflow.data.capacity import (CC_GRID, CV_GRID, GRID, REFERENCE, charge_curve,
                                           discharge_curve, history_sources, read_history)
from anchortrendflow.data.capacity_windows import CapacityWindows, encode_history
from anchortrendflow.experiments import capacity as cap
from anchortrendflow.sampling import encode_condition, forward_with_encoded_condition


class CurveTests(unittest.TestCase):
    def test_charge_stages_and_no_extrapolation(self):
        block = np.array([[1, 1, 0., 3.4, 0., 8.],
                          [1, 2, .55, 4., 0., 8.6], [1, 2, .55, 4.2, 0., 9.],
                          [1, 3, 0., 4.1, 0., 9.],
                          [1, 4, .55, 4.2, 0., 9.01], [1, 4, .05, 4.2, 0., 9.11]])
        result = charge_curve(block)
        np.testing.assert_allclose(result[:50], .6 + (CC_GRID-4.)*2)
        np.testing.assert_allclose(result[50:], .01 + (.55-CV_GRID)*.2)
        block[-1, 2] = .06
        with self.assertRaisesRegex(ValueError, "incomplete grid"):
            charge_curve(block)

    def test_first_crossing_and_counter_baseline(self):
        block = np.array([[1, 6, 0, 4.1, 5], [1, 7, -1.1, 4, 5.01],
                          [1, 7, -1.1, 3.5, 5.51], [1, 7, -1.1, 3.6, 5.6],
                          [1, 7, -1.1, 2.7, 6.11]])
        q, total = discharge_curve(block)
        self.assertAlmostEqual(total, 1.11)
        np.testing.assert_allclose(q[GRID > 3.5], 4.01 - GRID[GRID > 3.5])
        self.assertTrue(np.all(np.diff(q) >= 0))
        block[-1, 3] = 2.9
        with self.assertRaisesRegex(ValueError, "extrapolation"):
            discharge_curve(block)
        with self.assertRaises(ValueError):
            discharge_curve(block[1:])

    def test_causal_hold_and_anchor(self):
        np.testing.assert_array_equal(history_sources([False, True, False, False, False, False, True]),
                                      [-1, 1, 1, 1, 1, -1, 6])
        with patch("anchortrendflow.data.capacity.read_channel") as read:
            read.return_value = (np.column_stack([np.arange(60), np.zeros((60, 4))]), 0, 1)
            with self.assertRaisesRegex(ValueError, "measured anchor"):
                read_history(["bad.xlsx"])
            with self.assertRaisesRegex(ValueError, "chronological"):
                read_history(["late.xlsx", "early.xlsx"])
            with self.assertRaisesRegex(ValueError, "different CS2 cells"):
                read_history(["CS2_37_A.xlsx", "CS2_38_B.xlsx"])


class CapacityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = CapacityWindows()
        cls.packed = cls.data.bank()

    def test_split_and_reference_support(self):
        self.assertEqual(self.data.fit_count, 1326)
        b = self.packed
        self.assertEqual(set(b["battery"]), {"CS2_35", "CS2_36"})
        for h, n in zip((10, 20, 30, 40), (225, 127, 71, 26)):
            w = self.data.windows("test", h)
            self.assertEqual(w["reference"].shape, (n, h))
            self.assertTrue((w["battery_id"] == "CS2_38").all())
            np.testing.assert_array_equal(w["target_cycles"], w["origin_cycle"][:, None]+np.arange(1, h+1))
        d = self.data.data
        for battery in np.unique(b["battery"]):
            cell = np.flatnonzero(d["battery"] == battery)
            use = b["battery"] == battery
            j = cell[b["origin"][use]-1]
            r, lead = np.where(b["valid"][use])
            t = j[r]+lead+1
            self.assertTrue(d["valid"][t].all())
            np.testing.assert_array_equal(d["segment"][j[r]], d["segment"][t])
            np.testing.assert_array_equal(b["totals"][b["rows"][use, -1]], d["capacity_ah"][j])

    def test_inputs_and_target_isolation(self):
        data = CapacityWindows()
        w = data.windows("test", 40)
        q, total = w["curves_ah"], w["capacity_ah"]
        x = encode_history(q, total, data.scale)
        self.assertEqual(x.shape, (26, 50, 101))
        self.assertFalse(x[:, REFERENCE, 1:].any())
        with self.assertRaises(ValueError):
            encode_history(q[:, :, :-1], total, data.scale)
        with self.assertRaises(ValueError):
            encode_history(q[:, :, ::-1], total, data.scale)
        d = data.data
        future = (d["battery"] == "CS2_38") & (d["cycle"] > w["origin_cycle"][0])
        d["curves_ah"][future] = np.nan
        d["capacity_ah"][future] = np.nan
        changed = data.windows("test", 40)
        for name in ("curves_ah", "capacity_ah"):
            np.testing.assert_array_equal(changed[name][0], w[name][0])
        for name, value in data.bank().items():
            np.testing.assert_array_equal(value, self.packed[name])

    def test_memory_and_cnn(self):
        cfg = cap.config(10, 0, 1, 20, 40)
        bank, scale = cap.unpack_bank(self.packed, 10, "cpu")
        w = self.data.windows("train", 10)
        x = encode_history(w["curves_ah"][:2], w["capacity_ah"][:2], scale)
        ids = w["battery_id"][:2]
        self.assertEqual(set(ids), {"CS2_35"})
        bank["offset"][bank["ids"] == 0] = torch.nan
        bank["offset"][~bank["valid"]] = torch.nan
        refs = cap.references(cfg, x, bank, ids)
        self.assertTrue(torch.isfinite(refs).all())
        model = cap.base.make_model(cfg, torch.ones(10), "cpu").eval()
        history = torch.tensor(x, requires_grad=True)
        ctx = encode_condition(model, history, refs)
        ctx["global"].sum().backward()
        self.assertEqual(history.grad[..., 0].count_nonzero(), 0)
        self.assertGreater(history.grad[..., -20:].abs().sum(), 0)
        state, t = torch.randn(2, 60), torch.rand(2)
        direct = model(state, t, history, neighbors=refs)
        torch.testing.assert_close(direct, forward_with_encoded_condition(model, state, t, ctx))
        self.assertEqual(direct[:, :50].count_nonzero(), 0)

    def test_paired_support_and_future_isolation(self):
        paired = CapacityWindows(paired=True)
        b = paired.bank()
        for key, value in self.packed.items():
            np.testing.assert_array_equal(b[key][:, :100] if key == "curves" else b[key], value)
        w = paired.windows("test", 40)
        before = w["curves_ah"][0].copy()
        self.assertEqual(before.shape, (50, 200))
        d = paired.data
        future = (d["battery"] == "CS2_38") & (d["cycle"] > w["origin_cycle"][0])
        d["curves_ah"][future] = np.nan
        np.testing.assert_array_equal(before, paired.windows("test", 40)["curves_ah"][0])
        np.testing.assert_array_equal(b["curves"], paired.bank()["curves"])

    def test_paired_encoder_and_cross_cell_retrieval(self):
        paired = CapacityWindows(paired=True)
        bank, scale = cap.unpack_bank(paired.bank(), 10, "cpu")
        cfg = cap.config(10, 0, 1, temperature=40.)
        cfg.update(paired_curves=True, profile="contrast", local=7, gain_power=1.)
        w = paired.windows("train", 10)
        x = encode_history(w["curves_ah"][:2], w["capacity_ah"][:2], scale)
        self.assertFalse(x[:, REFERENCE, 1:].any())
        bank["offset"][bank["ids"] == 0] = torch.nan
        bank["offset"][~bank["valid"]] = torch.nan
        refs = cap.references(cfg, x, bank, w["battery_id"][:2])
        self.assertTrue(torch.isfinite(refs).all())
        self.assertTrue((refs[..., -2] >= .25).all() and (refs[..., -2] <= 1).all())
        h = torch.tensor(x, requires_grad=True)
        model = cap.base.make_model(cfg, torch.ones(10), "cpu").eval()
        ctx = encode_condition(model, h, refs)
        ctx["global"].sum().backward()
        self.assertEqual(h.grad[..., 0].count_nonzero(), 0)
        for part in h.grad[..., 1:].split((100, 50, 50), dim=2):
            self.assertGreater(part.abs().sum(), 0)
        with self.assertRaisesRegex(ValueError, "Paired model"):
            cap.phase_keys(h[..., :101], "contrast")


if __name__ == "__main__":
    unittest.main()
