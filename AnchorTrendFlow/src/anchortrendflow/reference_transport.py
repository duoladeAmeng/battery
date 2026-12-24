"""Contract conditional DiT samples towards a reference according to match quality."""
import torch
from torch import nn


class ReferenceTransport(nn.Module):
    def __init__(self, train_history, train_offset, soh_scale):
        super().__init__()
        key = self.key(train_history)
        self.register_buffer("keys", key)
        self.register_buffer("offsets", train_offset)
        self.register_buffer("soh_scale", torch.as_tensor(soh_scale, dtype=key.dtype))

    @staticmethod
    def key(history):
        key = history[:, :, [0, 1, 3, 4]]
        return key - key.mean(dim=1, keepdim=True)

    def forward(self, history, samples):
        """Inputs in standardized coordinates. Samples are offsets [draw, batch, H]."""
        distance = (self.key(history)[:,None] - self.keys).square().mean(2)
        score = (distance + 1e-6).log().mean(-1)
        top, index = score.topk(3, largest=False)
        weights = (-2 * top).softmax(1)
        reference = (weights.unsqueeze(-1) * self.offsets[index]).sum(1)
        mismatch = top[:, :1].exp()
        # A one-SOH-percentage-point floor in standardized coordinates.
        floor = (0.01 / self.soh_scale).square()
        gain = mismatch / (mismatch + floor + samples.var(0, unbiased=False))
        # Translate the entire sample cloud so point correction preserves dispersion.
        median = torch.quantile(samples, 0.5, dim=0)
        shift = (1 - gain) * (reference - median)
        return samples + shift, reference, gain
