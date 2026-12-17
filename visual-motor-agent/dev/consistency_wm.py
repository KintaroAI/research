"""Task 00197. Align a free second forecast with a detached observed-history forecast."""
import torch
from torch.nn.functional import mse_loss

import clip_train as C
import latent_wm as L


class Model(L.Model):
    def __init__(self, cfg):
        if cfg.get("consistency") not in (0., .5) or cfg.get("two_blocks") != 1:
            raise ValueError("Use --consistency 0 or 0.5 and --two_blocks 1")
        super().__init__(cfg)

    def losses(self, frames, lead=0):
        if lead or frames.size(1) != self.train_window:
            raise ValueError(f"Expected {self.train_window} frames")
        x = frames.float() / 255
        past = self.codes(frames[:, :-2*self.block])
        truth = self.codes(frames[:, -2*self.block:])
        rec = mse_loss(self.paint(torch.cat([past, truth], 1)), x)
        first = self.block_codes(past)
        second = self.block_codes(torch.cat([past, first], 1)[:, -past.size(1):])
        with torch.no_grad():
            real = truth[:, :first.size(1)]
            teacher = self.block_codes(torch.cat([past, real], 1)[:, -past.size(1):])
            self.last["hold"] = mse_loss(past[:, -1:].expand_as(truth), truth).item()
        predicted = torch.cat([first, second], 1)
        code = mse_loss(predicted, truth.detach()) + self.cfg["consistency"] * mse_loss(second, teacher)
        return rec, code, mse_loss(self.paint(predicted), x[:, -2*self.block:])


class Latent(C.Latent):
    model_type = Model


def load(path, device="cpu"):
    return C.load(Model, path, device)


if __name__ == "__main__":
    L.life(**C.life_args(__doc__, consistency=dict(type=float, choices=(0., .5), required=True)),
           model_factory=Model)
