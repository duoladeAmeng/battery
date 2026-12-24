"""A DiT readout over reference trajectories with fixed values and learned logits."""
import torch
from torch import nn

from anchortrendflow.models.dit import DiTBlock, MultiscaleTrendHistoryEmbedder


class ReferenceAttention(nn.Module):
    def __init__(self, bank_size, length, horizon):
        super().__init__()
        self.register_buffer("bank", torch.zeros(bank_size, length, 9))
        self.register_buffer("offset", torch.zeros(bank_size, horizon))
        self.encoder = MultiscaleTrendHistoryEmbedder((1,length,9),16,0.0)
        self.project = nn.Linear(9,16)
        self.block = DiTBlock(16,1)
        self.readout = nn.Linear(16,1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def candidates(self, history, eligible=None):
        h = history - history.mean(1, keepdim=True)
        bank = self.bank - self.bank.mean(1, keepdim=True)
        dist = ((h[:,None] - bank).square().mean(2) + 1e-6).log()
        base = dist[:,:,[0,1,3,4]].mean(-1)
        if eligible is not None:
            base = base.masked_fill(~eligible, torch.inf)
        val, ix = base.topk(3,largest=False)
        evidence = dist.gather(1,ix[:,:,None].expand(-1,-1,9))
        return ix, -2*val, evidence-evidence.mean(1,keepdim=True)

    def forward(self, history, ix, logits, evidence):
        condition = self.encoder(history,train=self.training)
        tokens = self.block(self.project(evidence),condition)
        correction = self.readout(tokens).squeeze(-1).tanh()
        weight = (logits + correction).softmax(dim=1)
        return (weight[:,:,None]*self.offset[ix]).sum(1), correction
