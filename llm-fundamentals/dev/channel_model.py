"""F165. Factor channel maps while retaining full causal attention."""
import math

import torch
from torch import nn
import torch.nn.functional as F

from crossed import HEAD, attend, sinusoid
from story_normalized import _project

ARMS = ('Dense', 'Butterfly', 'Cycle', 'Fixed')


class Stage(nn.Module):
    """Pair bundle labels differing in one bit. Undo the pairing after BMM."""
    def __init__(self, inputs, outputs, groups, bit, inner):
        super().__init__()
        self.bit = bit
        self.weight = nn.Parameter(torch.empty(groups, inputs//groups, outputs//groups))
        scale = (inputs//groups)**-.5
        if inner:
            scale *= math.sqrt(3.)
        nn.init.uniform_(self.weight, -scale, scale)

    def forward(self, x):
        groups, n, m = self.weight.shape
        if groups == 1:
            return x @ self.weight[0]
        stride = 1 << self.bit
        # Canonical axes [upper bits, pairing bit, lower bits, bundle].
        a = x.reshape(-1, groups//stride, 2, stride, n//2)
        paired = a.transpose(2, 3).reshape(-1, groups, n)
        z = torch.bmm(paired.transpose(0, 1), self.weight).transpose(0, 1)
        a = z.reshape(-1, groups//stride, stride, 2, m//2)
        return a.transpose(2, 3).reshape(*x.shape[:-1], groups*m)


class Map(nn.Module):
    def __init__(self, arm, width, index, inputs, outputs):
        super().__init__()
        groups = 1 if arm == 'Dense' else width//(2*HEAD)
        levels = (width//HEAD).bit_length()-1
        bits = (range(levels) if arm == 'Butterfly' else
                [index % levels if arm == 'Cycle' else 0])
        outer = 0 if inputs > width else len(bits)-1
        self.stages = nn.ModuleList(
            Stage(inputs if j == 0 else width, outputs if j == len(bits)-1 else width,
                  groups, bit, j != outer) for j, bit in enumerate(bits))

    def forward(self, x):
        for stage in self.stages:
            x = stage(x)
        return x


class Layer(nn.Module):
    def __init__(self, arm, width, index):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.qkv = Map(arm, width, 4*index, width, 3*width)
        self.out = Map(arm, width, 4*index+1, width, width)
        self.up = Map(arm, width, 4*index+2, width, 4*width)
        self.down = Map(arm, width, 4*index+3, 4*width, width)
        self.qkv.register_forward_hook(_project)

    def forward(self, x):
        packed = self.qkv(self.norm1(x)).unflatten(-1, (-1, 3, HEAD))
        x = x + self.out(attend(packed, 'dense'))
        return x + self.down(F.gelu(self.up(self.norm2(x)), approximate='tanh'))


class Reader(nn.Module):
    kind = 'dense'

    def __init__(self, arm, width, depth=4):
        super().__init__()
        if arm not in ARMS or width < 2*HEAD or width & (width-1) or depth < 1:
            raise ValueError((arm, width, depth))
        self.arm, self.width = arm, width
        self.embed = nn.Embedding(256, width)
        nn.init.normal_(self.embed.weight, std=.03)
        self.layers = nn.ModuleList(Layer(arm, width, i) for i in range(depth))
        self.norm = nn.LayerNorm(width)

    def forward(self, tokens, *, last=False):
        x = self.embed(tokens) + sinusoid(self.width, tokens.device)[:tokens.size(1)]
        for layer in self.layers:
            x = layer(x)
        return F.linear(self.norm(x[:, -1] if last else x), self.embed.weight)
