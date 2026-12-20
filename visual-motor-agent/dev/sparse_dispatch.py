"""Task 00221. Exercise the live one-of-ten router on interleaved clips and on stitched inputs."""
import argparse
from pathlib import Path

import numpy as np
import torch

import sparse_route as R


def route(frames, weights, split=False):
    """Dispatch from observed pixels alone. Inputs can be mixed in any order."""
    _, features = R.tiles(frames)
    scores = (features @ R.PROJECTION).reshape(len(frames), 4, 4, 32, 10)
    # Gather winning readout rows directly, without constructing dense binary codes.
    winners = scores.argmax(-1) + 10*np.arange(32)
    logits = weights[:-1][winners].sum(3)
    if split:
        logits = logits.reshape(len(frames), 4, 2, 2, 3).mean((1, 3))
    else:
        logits = logits.mean((1, 2))
    return (logits + weights[-1]).argmax(-1)


@torch.inference_mode()
def forecast(models, weights, frames):
    """Invoke only the chosen expert for each clip and preserve input order."""
    choices = route(frames, weights)
    output = np.empty((len(frames), 16, 64, 64), np.uint8)
    for i in np.unique(choices):
        take = choices == i
        context = torch.from_numpy(frames[take, -R.F.CONTEXT:]).to(next(models[i].parameters()).device)
        output[take] = models[i].dream(context, 16).cpu().numpy()
    return choices, output


def check(previous, out, seed):
    # Each batch interleaves the same 64 origins from all three worlds. The expert
    # sees only the subset assigned to it. Use the same batch geometry as the FFN check.
    with np.load(out / f"routes_{seed}.npz") as saved:
        k = saved["methods"].tolist().index("one")
        w, expected, sides = saved["one"], saved["choices"][k], saved["sides"][k]
    models = [R.F.adapter(previous, f"Known_s{seed}", R.STEP, d).model.cuda().eval()
              for d in R.F.ROUTES]
    frames = [R.observations(R.F.exam_for(d, "work")) for d in R.F.ROUTES]
    choices, last = [], []
    for j in range(0, 256, 64):
        mixed = np.stack([x[j:j+64] for x in frames], axis=1).reshape(-1, 32, 64, 64)
        selected, pred = forecast(models, w, mixed)
        choices.append(selected.reshape(-1, 3))
        last.append(pred[:, -1].reshape(-1, 3, 64, 64))
    choices = np.concatenate(choices).T
    np.testing.assert_array_equal(choices, expected[:, 0])
    last = np.concatenate(last).transpose(1, 0, 2, 3)
    # Check equivalence when all dispatches went to the designated path.
    for i, d in enumerate(R.F.ROUTES):
        if np.all(choices[i] == i):
            with np.load(out / f"hidden_{seed}_{d}.npz") as data:
                np.testing.assert_array_equal(last[i], data["dense_last"])
    for j, name in enumerate(R.EXAMS):
        if j:
            frames = [R.observations(R.F.exam_for(d, name)) for d in R.F.ROUTES]
        for i in range(3):
            nxt = (i+1) % 3
            joined = np.concatenate([frames[i][..., :32], frames[nxt][..., 32:]], axis=-1)
            got = route(joined, w, split=True)
            np.testing.assert_array_equal(got.T, np.stack([sides[i, j, 0], sides[nxt, j, 1]]))
    print("Seed", seed, "live path counts", np.bincount(choices.ravel(), minlength=3),
          "designated matches", (choices == np.arange(3)[:, None]).sum(),
          "of 768. Stitched inputs verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(1, 2), required=True)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    check(**vars(parser.parse_args()))
