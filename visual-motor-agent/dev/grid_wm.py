"""Task 00180. Compare spatial compression with 1,024 values and 16 tokens per clip.

The encoder's own grid is 2 x 2 x 256 or 8 x 8 x 16. A fixed permutation
gives the transformer exactly the 4 x 4 x 64 layout of the original model.
The decoder reverses the permutation before its learned upsampling stages.
"""
import torch
from torch import nn
from torch.nn import functional as F

import clip_train as C
import latent_wm as L


# Within 0.18% of each baseline component's parameter count at depth 32.
WIDTHS = {2: (16, 32, 64, 128, 232), 8: (48, 144, 256)}


class Eye(nn.Module):
    def __init__(self, grid_size, channels, code):
        super().__init__()
        down = []
        for left, right in zip(channels, channels[1:]):
            down.extend([nn.Conv2d(left, right, 4, 2, 1), nn.SiLU()])
        self.net = nn.Sequential(*down)
        self.out = nn.Conv2d(channels[-1], code, 1)
        self.pack = nn.PixelShuffle(2) if grid_size == 2 else nn.PixelUnshuffle(2)

    def forward(self, x, raw=False):
        r = self.out(self.net(x))
        z = self.pack(torch.tanh(r))
        return (z, self.pack(r)) if raw else z


class Hand(nn.Module):
    def __init__(self, grid_size, channels, code):
        super().__init__()
        self.unpack = nn.PixelUnshuffle(2) if grid_size == 2 else nn.PixelShuffle(2)
        self.inp = nn.Conv2d(code, channels[-1], 1)
        up = []
        for i in range(len(channels) - 1, 0, -1):
            up.append(nn.ConvTranspose2d(channels[i], channels[i-1], 4, 2, 1))
            if i > 1:
                up.append(nn.SiLU())
        self.net = nn.Sequential(*up)

    def forward(self, z):
        return torch.sigmoid(self.net(F.silu(self.inp(self.unpack(z)))))


class Model(L.Model):
    def __init__(self, cfg):
        grid = cfg.get("grid_size")
        if not isinstance(grid, int) or grid not in WIDTHS:
            raise ValueError("Choose --grid_size 2 or 8")
        c = dict(L.DEFAULT, **cfg)
        if (c["size"], c["clip"], c["tokens"], c["code"], c["depth"]) != (64, 4, 16, 64, 32):
            raise ValueError("Use 64 x 64 images, --clip 4 --tokens 16 --code 64 --depth 32")
        if not c["joint"] or c["two_blocks"] or c.get("refine_steps"):
            raise ValueError("Use --joint 1 with one forecast block and one pass")
        # Draw the baseline first so all predictor tensors start exactly as in Eight.
        super().__init__(cfg)
        channels = (self.clip, *WIDTHS[grid])
        native_code = c["code"] * self.grid**2 // grid**2
        self.eye = Eye(grid, channels, native_code)
        self.hand = Hand(grid, channels, native_code)


def life(config, seed, out, *, grid_size, **options):
    return L.life(config, seed, out, model_factory=Model, grid_size=grid_size, **options)


def load(path, device="cpu"):
    return C.load(Model, path, device)


class Latent(C.Latent):
    model_type = Model


def main():
    life(**C.life_args(__doc__, grid_size=dict(type=int, choices=tuple(WIDTHS), required=True)))


if __name__ == "__main__":
    main()
