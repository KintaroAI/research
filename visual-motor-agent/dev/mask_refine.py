"""Task 00195. Mask the history once per example, then reuse it for all drafts."""
import clip_train as C
import latent_wm as L
import refine_wm
import regular_wm as R


class Model(refine_wm.Model):
    def __init__(self, cfg):
        if cfg.get("perturb") != "mask" or cfg.get("refine_steps") != 4:
            raise ValueError("Expected masked histories with four drafts")
        super().__init__(cfg)

    def drafts(self, z, passes=None):
        if self.training:
            sample = R.draw("mask", z.shape, device=z.device)
            z = R.perturb(z, "mask", sample)
        return super().drafts(z, passes)


class Latent(C.Latent):
    model_type = Model


def load(path, device="cpu"):
    return C.load(Model, path, device)


if __name__ == "__main__":
    L.life(**C.life_args(__doc__), model_factory=Model, refine_steps=4, perturb="mask")
