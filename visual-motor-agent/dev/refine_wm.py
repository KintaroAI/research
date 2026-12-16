"""Task 00176. Draft and correct the same future grids with one shared transformer.

Training counts the blank draft as pass one. At evaluation, stopping early applies
the same pass limit to every block, including blocks reached by feeding predictions
back into the observed history. No new parameters or random samples are needed.
"""
import torch
from torch.nn.functional import mse_loss

import clip_train as C
import latent_wm as L


class Model(L.Model):
    def __init__(self, cfg):
        steps = cfg.get("refine_steps")
        if not isinstance(steps, int) or steps not in (2, 4):
            raise ValueError("Train with --passes 2 or 4, including the initial draft")
        if cfg.get("joint") != 1 or cfg.get("two_blocks"):
            raise ValueError("Refinement requires --joint 1 on a single forecast block")
        super().__init__(cfg)
        self.refine_steps = steps

    def pass_count(self, passes):
        if passes is None:
            return self.refine_steps
        if not isinstance(passes, int) or passes not in (1, 2, 4) or passes > self.refine_steps:
            raise ValueError("Use 1, 2 or 4 passes, up to the number used in training")
        return passes

    def drafts(self, z, passes=None):
        """Return each estimate of the next block. The history z stays fixed."""
        count = self.pass_count(passes)
        estimates = [super().block_codes(z)]
        for _ in range(1, count):
            draft = estimates[-1]
            estimates.append(draft + self.predictor.ahead_block(z, draft=draft))
        return estimates

    def block_codes(self, z, passes=None, gen=None):
        return self.drafts(z, passes)[-1]

    def dream(self, frames, H, decode="mode", gen=None, passes=None):
        return super().dream(frames, H, decode, gen, self.pass_count(passes))

    def losses(self, frames, lead=0):
        """Reconstruct each real frame once and supervise each estimate equally."""
        if lead or frames.size(1) != self.train_window:
            raise ValueError(f"Expected a window of {self.train_window} frames")
        x = frames.float() / 255
        past = self.codes(frames[:, :-self.block])
        target = self.codes(frames[:, -self.block:])
        reconstruction = mse_loss(self.paint(torch.cat([past, target], 1)), x)
        self.last["hold"] = mse_loss(past[:, -1:].detach().expand_as(target), target.detach()).item()

        # Batch all drafts for a single decoder call. Flatten only the pass and time axes.
        grids = torch.stack(self.drafts(past), dim=1)
        pictures = self.paint(grids.flatten(1, 2)).unflatten(1, (self.refine_steps, self.block))
        code = mse_loss(grids, target.detach()[:, None].expand_as(grids))
        pixels = mse_loss(pictures, x[:, None, -self.block:].expand_as(pictures))
        return reconstruction, code, pixels


def life(config, seed, out, *, passes, **options):
    """Use the same watching, replay, optimization and checkpoint schedule as Four."""
    return L.life(config, seed, out, model_factory=Model, refine_steps=passes, **options)


def load(path, device="cpu"):
    return C.load(Model, path, device)


class Latent(C.Latent):
    model_type = Model


def main():
    life(**C.life_args(__doc__, passes=dict(type=int, choices=(2, 4), required=True)))


if __name__ == "__main__":
    main()
