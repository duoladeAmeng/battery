"""Masked flow loss, changing masks under CUDA graph replay, and token isolation."""
import copy
import unittest

import torch
from flow_matching.path import AffineProbPath
from flow_matching.path.scheduler import CondOTScheduler

from anchortrendflow.experiments.lead_memory import masked_rms
from anchortrendflow.flow_matching import _flow_loss, train_step
from anchortrendflow.models.dit import AnchorTrendFlowModel, InitializerNet
from anchortrendflow.models.lead_memory import InnovationMemory


class MaskedFlowTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(372)
        self.valid = torch.tensor([[1, 0, 1, 0], [0, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool)
        self.x = torch.randn(3, 50, 9)
        self.y = torch.cat([self.x[:, :, 0], torch.randn(3, 4)], 1)
        self.refs = torch.randn(3, 4, 8, 9)
        self.refs[..., :4] = .3
        self.refs[..., -2:] = .8
        self.net = AnchorTrendFlowModel(input_dim=54, input_shape=(1, 50, 9),
                    mask_size=50, encoder="multiscale_trend", offset_rms=torch.ones(4),
                    reference_attention=InnovationMemory(4, 24., .65))
        self.net.match_embedder = torch.nn.Linear(4, 16)
        self.net.dispersion_gate, self.net.lag_precision = True, 3.
        # Exercise actual token mixing rather than the identity initialization.
        with torch.no_grad():
            for block in self.net.blocks:
                block.adaLN_modulation[-1].bias[32:48] = 1.
        self.net.eval()

    def test_only_measured_offsets_set_scale(self):
        y = self.y[:, 50:].masked_fill(~self.valid, torch.nan)
        expected = torch.stack([v[m].square().mean().sqrt() for v,m in zip(y.T,self.valid.T)])
        torch.testing.assert_close(masked_rms(y, self.valid), expected)
        with self.assertRaises(ValueError):
            masked_rms(y, torch.zeros_like(self.valid))

    def test_no_information_from_hidden_tokens(self):
        times = torch.tensor([.01,.6,.999])
        state = self.y.clone().requires_grad_()
        v = self.net(state, times, self.x, neighbors=self.refs, target_mask=self.valid)[:, 50:]
        grad = torch.autograd.grad(v[self.valid].sum(), state)[0][:, 50:]
        self.assertEqual(grad[~self.valid].count_nonzero().item(), 0)
        self.assertGreater(grad[self.valid].abs().max().item(), 0)
        other = self.y.clone()
        other[:, 50:][~self.valid] += 500
        changed = self.net(other, times, self.x, neighbors=self.refs, target_mask=self.valid)[:, 50:]
        torch.testing.assert_close(v[self.valid], changed[self.valid], atol=0, rtol=0)

    def test_weighted_loss_and_complete_limit(self):
        state, t = self.y, torch.tensor([.99,.8,.3])
        dx = torch.randn_like(state)
        dx[:, :50] = 0
        args = dict(state=state, time=t, context=self.x, velocity=dx, neighbors=self.refs,
                    residual_penalty=torch.arange(1.,5.))
        prior = _flow_loss(self.net, args, .1, .2)
        full = _flow_loss(self.net, dict(args, target_mask=torch.ones_like(self.valid)), .1, .2)
        torch.testing.assert_close(prior, full, atol=2e-6, rtol=1e-5)
        weights = torch.tensor([1., 1., 2., 4.])
        args.update(target_mask=self.valid, lead_weight=weights)
        loss = _flow_loss(self.net, args, .1, .2)
        v, r = self.net(state, t, self.x, neighbors=self.refs, target_mask=self.valid, return_residual=True)
        v = v[:, 50:]
        costs = (v-dx[:, 50:]).square() + r.square()*args["residual_penalty"]
        costs += .1*v.square() + .2*(state[:, 50:]+(1-t[:, None])*v).square()
        w = (weights * self.valid)[self.valid]
        expected = (costs[self.valid]*w).sum()/w.sum() * 4/54
        torch.testing.assert_close(loss, expected)

    def step(self, net, mask, hidden, cache=None):
        device = next(net.parameters()).device
        labels = self.y.clone()
        labels[:, 50:][~mask] = hidden
        opt = torch.optim.SGD(net.parameters(), lr=.001)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.)
        batch = dict(feature=self.x, label=labels, target_mask=mask, neighbors=self.refs,
                     residual_penalty=torch.ones(4))
        torch.manual_seed(98)
        return train_step(net, InitializerNet(54,50), batch, AffineProbPath(scheduler=CondOTScheduler()),
                          opt, sched, device, graph_cache=cache)

    def test_invalid_labels_never_enter_path_or_update(self):
        a, b = copy.deepcopy(self.net), copy.deepcopy(self.net)
        self.assertEqual(self.step(a, self.valid, torch.nan), self.step(b, self.valid, 1.e9))
        torch.testing.assert_close(a.state_dict(), b.state_dict(), atol=0, rtol=0)
        with self.assertRaises(ValueError):
            self.step(a, torch.zeros_like(self.valid), 0.)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_graph_updates_mask(self):
        a, b = copy.deepcopy(self.net).cuda(), copy.deepcopy(self.net).cuda()
        cache = {}
        for mask in (self.valid, ~self.valid):
            loss = self.step(a, mask, torch.nan, cache)
            self.assertAlmostEqual(loss, self.step(b, mask, torch.nan), places=5)
        self.assertEqual(len(cache), 1)
        torch.testing.assert_close(a.state_dict(), b.state_dict(), atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
