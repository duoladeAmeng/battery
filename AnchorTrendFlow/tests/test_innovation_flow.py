"""Tests for query-dependent motion transfer in AnchorTrendFlow."""
import unittest

import torch

from anchortrendflow.models.dit import AnchorTrendFlowModel
from anchortrendflow.models.lead_memory import InnovationMemory, LeadMemory, lookup
from anchortrendflow.sampling import encode_condition, forward_with_encoded_condition


class InnovationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.x = torch.randn(4, 50, 9)
        self.x[0, :, 0] = 1.
        self.x[1, :, 0] = torch.arange(50) * .05
        self.bank = dict(x=torch.randn(32, 50, 9), ids=torch.arange(32) % 2,
                         offset=torch.randn(32, 40), valid=torch.ones(32, 40, dtype=torch.bool))
        self.bank["valid"][1::4, 7] = False

    def refs(self):
        return lookup(self.x, self.bank, query_ids=torch.zeros(4), style="health",
                      local=3, k=6, innovation_channels=(2, 3, 6, 7, 8))

    def test_history_only_and_masks(self):
        refs = self.refs()
        self.assertTrue((refs[0, ..., -1] == 0.).all())
        torch.testing.assert_close(refs[1, :, 0, -1], .05 * torch.arange(1, 41))
        self.assertTrue(((refs[..., -2] >= .5) & (refs[..., -2] <= 1.)).all())
        self.bank["offset"][~self.bank["valid"]] = torch.nan
        self.bank["offset"][self.bank["ids"] == 0] = torch.nan
        torch.testing.assert_close(refs, self.refs(), rtol=0, atol=0)

    def test_unity_transfer_matches_original(self):
        refs = self.refs()
        c = torch.randn(4, 16)
        plain = LeadMemory(16, 3, False, local=3, power=1.)
        original = plain(c, refs[..., :-2])
        no_transfer = InnovationMemory(3, 24., .65, transfer=False)
        torch.testing.assert_close(no_transfer(c, refs)[..., :3], original)
        refs[..., -2] = 1.
        torch.testing.assert_close(InnovationMemory(3, 24., .65)(c, refs)[..., :3], original)

    def test_velocity_consistency(self):
        m = AnchorTrendFlowModel(input_dim=90, input_shape=(1, 50, 9), mask_size=50,
                                encoder="multiscale_trend", offset_rms=torch.linspace(.03, .15, 40),
                                reference_attention=InnovationMemory(3, 24., .65))
        m.match_embedder = torch.nn.Linear(4, 16)
        m.dispersion_gate, m.lag_precision = True, 3.
        m.eval()
        refs = self.refs()
        state, t = torch.randn(4, 90), torch.tensor([.9, .5, .0, 1.])
        pred, residual = m(state, t, self.x, neighbors=refs, return_residual=True)
        ctx = encode_condition(m, self.x, refs)
        torch.testing.assert_close(pred, forward_with_encoded_condition(m, state, t, ctx))
        self.assertTrue(torch.isfinite(pred).all())
        self.assertEqual(pred[:, :50].count_nonzero(), 0)
        offset, du, _, _ = ctx["drift"].unbind(-1)
        terminal = state[:, 50:] + (1.-t[:, None])*pred[:, 50:]
        torch.testing.assert_close(terminal - offset - .5*du, residual)
        pred.square().mean().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.final.parameters()))


if __name__ == "__main__":
    unittest.main()
