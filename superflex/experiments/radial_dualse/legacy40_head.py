"""CPU-testable independent existence head for the opt-in old recipe."""
import torch
from torch import nn
from .heads import RadialDualSEHead


class Legacy40Head(RadialDualSEHead):
    def __init__(self, emb_dims, ctx):
        super().__init__(emb_dims, ctx)
        probability = float(ctx.last_existence_init_probability)
        if not 0 < probability < 1:
            raise ValueError('Initial existence must be strictly between 0 and 1')
        self.last_existence_head = nn.Linear(emb_dims, 1)
        nn.init.zeros_(self.last_existence_head.weight)
        with torch.no_grad():
            self.last_existence_head.bias.fill_(torch.logit(torch.tensor(probability)))

    def forward(self, x):
        out = super().forward(x)
        # First 15 retain pretrained existence; last starts ON with p=.98.
        out['exist'] = torch.cat((out['exist'][:, :-1],
                                 self.last_existence_head(x[:, -1:]).sigmoid()), 1)
        return out
