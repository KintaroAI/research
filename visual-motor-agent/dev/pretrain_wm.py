"""Task 00178. Reconstruct through tick 10,000, then train Eight's predictor.

Use --after adapt to continue joint training or --after freeze to hold both
the encoder and decoder fixed. The replay and optimizer states span the switch.
"""
import clip_train as C
import latent_wm as L


PRETRAIN_TICKS = 10000
AFTER = ("adapt", "freeze")


class Model(L.Model):
    def __init__(self, cfg):
        if cfg.get("after") not in AFTER:
            raise ValueError("Choose --after adapt or freeze")
        if cfg.get("joint") != 1 or cfg.get("two_blocks") or cfg.get("refine_steps"):
            raise ValueError("Use --joint 1 with a single forecast block and a single pass")
        if cfg.get("pretrain_ticks", PRETRAIN_TICKS) != PRETRAIN_TICKS:
            raise ValueError(f"Expected reconstruction through tick {PRETRAIN_TICKS}")
        super().__init__(dict(cfg, pretrain_ticks=PRETRAIN_TICKS))


def update(tick, model, opt_ae, opt_p, frames, lead=0):
    """The phase boundary counts real ticks, including the first incomplete windows."""
    if lead or frames.size(1) != model.train_window:
        raise ValueError(f"Expected a window of {model.train_window} frames")
    phase = "reconstruct" if tick <= model.cfg["pretrain_ticks"] else model.cfg["after"]
    if phase != model.last.get("phase"):
        if phase == "freeze":
            opt_ae.zero_grad(set_to_none=True)
            model.eye.requires_grad_(False)
            model.hand.requires_grad_(False)
        model.last["phase"] = phase
        print(f"tick {tick}  training phase {phase}", flush=True)

    if phase == "adapt":
        return L.update(model, opt_ae, opt_p, frames, lead)

    # Keep all three error readings, including those used only for diagnostics.
    reconstruction, code, pixels = model.losses(frames)
    if phase == "reconstruct":
        opt_ae.zero_grad(set_to_none=True)
        reconstruction.backward()
        opt_ae.step()
    else:
        # Fixed decoder parameters still allow pixel gradients into the predicted codes.
        opt_p.zero_grad(set_to_none=True)
        (code + model.cfg["pix"] * pixels).backward()
        opt_p.step()
    return reconstruction.item(), code.item(), pixels.item()


def life(config, seed, out, *, after, **options):
    return L.life(config, seed, out, model_factory=Model, step_fn=update, after=after, **options)


def load(path, device="cpu"):
    return C.load(Model, path, device)


class Latent(C.Latent):
    model_type = Model


def main():
    life(**C.life_args(__doc__, after=dict(choices=AFTER, required=True)))


if __name__ == "__main__":
    main()
