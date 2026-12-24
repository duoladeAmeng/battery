"""Small CPU checks, including compatibility with the original L50 checkpoint."""
import unittest

import torch

from anchortrendflow.models.dit import AnchorTrendFlowModel
from anchortrendflow.models.lead_memory import lookup, LeadMemory
from anchortrendflow.paths import PAPER
from anchortrendflow.sampling import encode_condition, forward_with_encoded_condition


class MemoryChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(16)
        self.x = torch.randn(4, 50, 9)
        self.bank = dict(x=torch.randn(30, 50, 9), ids=torch.arange(30) % 2,
                         offset=torch.randn(30, 10), valid=torch.ones(30, 10, dtype=torch.bool))
        self.bank["valid"][1::4, 0] = False

    def test_excludes_query_cell_and_invalid_labels(self):
        for style in ("shape", "health", "trend"):
            bank = {k: v.clone() for k, v in self.bank.items()}
            def read():
                return lookup(self.x, bank, query_ids=torch.zeros(4), local=3, style=style, k=5)
            before = read()
            bank["offset"][~bank["valid"]] = torch.nan
            bank["offset"][bank["ids"] == 0] = torch.nan
            torch.testing.assert_close(read(), before)
            bank["valid"][:, 1] = False
            with self.assertRaises(ValueError):
                read()

    def test_gate_gradients_history_mask_and_cached_integration(self):
        model = AnchorTrendFlowModel(input_dim=60, input_shape=(1, 50, 9), mask_size=50,
                                     encoder="multiscale_trend", offset_rms=torch.full((10,), .1),
                                     reference_attention=LeadMemory(16, 3, False, local=3, power=1.))
        model.match_embedder = torch.nn.Linear(3, 16)
        model.eval()
        for style in ("health", "trend"):
            refs = lookup(self.x, self.bank, local=3, style=style)
            t = torch.tensor([0., .2, .7, 1.])
            state = torch.randn(4, 60)
            velocity = model(state, t, self.x, neighbors=refs)
            cache = encode_condition(model, self.x, refs)
            torch.testing.assert_close(velocity, forward_with_encoded_condition(model, state, t, cache))
            self.assertTrue(torch.isfinite(velocity).all())
            self.assertEqual(velocity[:, :50].count_nonzero(), 0)
            model.zero_grad()
            velocity[:, 50:].square().mean().backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.final.parameters()))


    def test_dispersion_field_and_frozen_gate_solution(self):
        model = AnchorTrendFlowModel(input_dim=60, input_shape=(1, 50, 9), mask_size=50,
                                     encoder="multiscale_trend", offset_rms=torch.linspace(.03, .15, 10),
                                     reference_attention=LeadMemory(16, 3, False, local=3, power=1.))
        model.match_embedder = torch.nn.Linear(3, 16)
        model.dispersion_gate = True
        model.eval()
        refs = lookup(self.x, self.bank, local=3, style="health")
        t = torch.linspace(.05, .98, 4)
        state = torch.randn(4, 60)
        direct, residual = model(state, t, self.x, neighbors=refs, return_residual=True)
        ctx = encode_condition(model, self.x, refs)
        torch.testing.assert_close(direct, forward_with_encoded_condition(model, state, t, ctx))
        self.assertEqual(direct[:, :50].count_nonzero(), 0)
        drift, mismatch, relative = ctx["drift"].unbind(-1)
        mean = drift + .5 * mismatch
        endpoint = state[:, 50:] + (1 - t[:, None]) * direct[:, 50:]
        torch.testing.assert_close(endpoint - mean, residual)
        residual.square().mean().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.final.parameters()))
        with torch.no_grad():
            for param in model.final.parameters():
                param.zero_()
            step = t[:, None]
            scale = relative * model.offset_velocity.rms
            noise = torch.randn_like(mean)
            std = ((1-step)**2 + (step*scale)**2).sqrt()
            state[:, 50:] = step * mean + std * noise
            derivative = mean + (step * scale.square() - (1-step)) * noise / std
            actual = model(state, t, self.x, neighbors=refs)
            torch.testing.assert_close(actual[:, 50:], derivative, atol=1e-5, rtol=1e-5)

    def test_original_checkpoint(self):
        path = PAPER / "runs/original/H10_seed0/model.pth"
        model = AnchorTrendFlowModel(input_dim=60, input_shape=(1, 50, 9), mask_size=50,
                                     encoder="multiscale_trend")
        if not path.exists():
            self.skipTest("Original checkpoint unavailable")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        model.eval()
        state, t = torch.randn(4, 60), torch.rand(4)
        hidden = model.first(state.unsqueeze(1)).transpose(1, 2) + model.pos_embed
        emb = model.t_embedder(t) + model.y_embedder(self.x.unsqueeze(1), train=False)
        for block in model.blocks:
            hidden = block(hidden, emb)
        original = model.final(hidden, emb).squeeze(-1) * model.mask
        torch.testing.assert_close(model(state, t, self.x), original, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
