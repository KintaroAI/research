"""Recheck vm443 training prefixes and sampled final rollouts from the tagged sources."""
import argparse
from pathlib import Path

import numpy as np
import torch

import cmdtexture
from manyblocks import SAVES, Stream
from passdepth import BASELINE, PASSES, Training
from ratecontrol_check import manifest, verified
import shared_vision
from twopass_eval import load_checkpoint


def updates(folder, arm, vision, files):
    """Exact match of every training term through the first checkpoint."""
    with np.load(verified(folder, files, "schedule.npz"), allow_pickle=False) as f:
        stream = Stream(dict(f), "cuda")
    train = Training(shared_vision.load("cuda", folder=vision), True, arm)
    generator = torch.Generator(device="cuda").manual_seed(45403)
    k = SAVES[0]
    terms = torch.empty((k, PASSES[arm]), device="cuda")
    for i in range(k):
        terms[i].copy_(train.step(*stream.batch(i, "Denoise", generator)))
    expected = np.load(folder/"terms.npy", allow_pickle=False)
    np.testing.assert_array_equal(terms.cpu().numpy(), expected[:k], strict=True)
    checkpoint = load_checkpoint(folder, arm, k, "cuda")
    for name, value in checkpoint.state_dict().items():
        torch.testing.assert_close(value, train.model.state_dict()[name], rtol=0, atol=0)
    print(arm, "replayed all losses and weights through", k, "updates.")


@torch.inference_mode()
def rollouts(folder, arm, files):
    """Repeat one full CUDA batch per condition with the released 40k model."""
    with np.load(verified(folder, files, "samples.npz"), allow_pickle=False) as f:
        data = dict(f)
    model = load_checkpoint(folder, arm, SAVES[-1], "cuda")
    total = 0
    for display in cmdtexture.ARMS:
        batches = list(cmdtexture.batches(display))
        batch, use = next((b, u) for b, u in batches if u == slice(None) and b.stop-b.start == 64)
        ids = (data["actions"][:, None] == cmdtexture.COMMANDS).argmax(1)
        if display == "Off":
            ids.fill(-1)
        target = data[display+"_0"]
        check = cmdtexture.ManyReadout(*(torch.as_tensor(x[batch], device="cuda")
                                        for x in (target, data["starts"], ids)))
        for s in cmdtexture.SIGMAS:
            key = f"{display}_{s}"
            raw = torch.as_tensor(data[key][batch], device="cuda")
            saved, stats = cmdtexture.loop(model, raw, check, saves=cmdtexture.SAVES)
            with np.load(folder/f"trace_{key}.npz", allow_pickle=False) as f:
                assert set(stats) == set(f.files)
                for name, values in stats.items():
                    np.testing.assert_array_equal(values[:, use], f[name][:, batch], strict=True)
            for t, frames in saved.items():
                with np.load(folder/f"frames/{key}_{t}.npz", allow_pickle=False) as f:
                    np.testing.assert_array_equal(frames[use], f["frames"][batch], strict=True)
            total += len(raw)
    print(arm, "matched every metric and saved image for", total, "clips over 1,000 passes.")


def replay(out, baseline, vision):
    files = manifest(baseline, BASELINE)
    for arm in PASSES:
        updates(out/arm, arm, vision, files)
        rollouts(out/arm, arm, files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "baseline", "vision"):
        parser.add_argument("--"+key, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.cuda.stream(torch.cuda.Stream()):
        replay(**vars(parser.parse_args()))
