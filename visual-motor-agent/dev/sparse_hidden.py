"""Task 00221, part 2. Mask post-GELU channels of the frozen vm-00205 Known models.

Each token in each of six blocks competes separately. Keep signed values,
without rescaling. The dense linear layers on either side still run in full.
"""
import argparse
from contextlib import ExitStack, closing, contextmanager
from functools import partial
from pathlib import Path

import numpy as np
import torch

import spare_forecast as F


MODES = ("dense", "local", "global", "random", "half")
STEP, HORIZON, RECORDING = 340000, 16, "work"
LAYERS, WIDTH, GROUP, WINNERS = 6, 768, 48, 5
KEEP = WIDTH // GROUP * WINNERS
RANDOM_SEED = 221


def fixed_masks():
    """One uniform subset per layer, independent of training seed, world and token."""
    rng = np.random.default_rng(RANDOM_SEED)
    masks = np.zeros((LAYERS, WIDTH), dtype=bool)
    for row in masks:
        row[rng.permutation(WIDTH)[:KEEP]] = True
    return masks


def retain(x, mode, fixed):
    if x.shape[-1] != WIDTH:
        raise ValueError("Expected the 768 channels of Eight")
    if mode == "dense":
        return x
    if mode == "random":
        return x.masked_fill(~fixed, 0)
    if mode not in ("local", "global", "half"):
        raise ValueError("Unknown channel mask")
    group = WIDTH if mode == "global" else GROUP
    n = KEEP if mode == "global" else (GROUP//2 if mode == "half" else WINNERS)
    values = x.unflatten(-1, (-1, group))
    # Ties retain earlier channels, including groups with many zero values.
    order = torch.argsort(values.abs(), dim=-1, descending=True, stable=True)[..., :n]
    kept = torch.zeros_like(values).scatter_(-1, order, values.gather(-1, order))
    return kept.flatten(-2)


@contextmanager
def intervention(model, mode, masks):
    """Temporarily filter only the outputs of feedforward GELUs."""
    blocks = model.predictor.blocks
    if len(blocks) != LAYERS or masks.shape != (LAYERS, WIDTH) or mode not in MODES:
        raise ValueError("Unexpected predictor or intervention")
    calls = np.zeros(LAYERS, np.int64)

    def filter_output(i, module, inputs, output):
        calls[i] += 1
        return retain(output, mode, masks[i])

    with ExitStack() as stack:
        for i, block in enumerate(blocks):
            gelu = block.mlp[1]
            if not isinstance(gelu, torch.nn.GELU):
                raise ValueError("Expected post-GELU feedforward activations")
            if mode != "dense":
                handle = gelu.register_forward_hook(partial(filter_output, i))
                stack.callback(handle.remove)
        yield calls


def observed(exam, e, s):
    """Eight uses the last 24 real frames, then feeds back its own first predicted block."""
    if exam.seed != F.E.EXAMS[RECORDING] or s.min() < 23 or s.max() + HORIZON >= exam.T:
        raise ValueError("Expected complete work-recording windows")
    return exam.frames[e[:, None], s[:, None] + np.arange(-23, 1)]


def readings(exam, e, s, frames, domain):
    """Match vm-00205 readers. Object axis contains only ball, both foods or square."""
    t = s + HORIZON
    row = dict(sq=F.E.W.sq(frames, exam.frames[e, t]))
    if domain == "orbit":
        xy, seen = F.orbit.detect(frames)
        found = seen[None]
        dist = np.where(found, np.linalg.norm(xy - exam.centres[e, t], axis=-1), 0.)
    else:
        d, f, kinds = F.E.W.read_things(exam, e, t-1, frames[:, None])
        take = np.array(kinds) == F.KINDS[domain][0]
        dist, found = d[take, :, 0], f[take, :, 0]
        if domain == "discs":
            centres = [F.E.TW.centre(frames, th) for th in exam.things(e, t) if th["kind"] == "food"]
            row["cdist"], row["cfound"], row["area"] = map(np.stack, zip(*centres))
    return dict(row, dist=dist, found=found, hits=found & (dist <= 2))


@torch.inference_mode()
def forecast(model, history, mode, masks):
    with intervention(model, mode, masks) as calls:
        chunks = [model.dream(batch, HORIZON).cpu() for batch in history.split(F.E.BATCH)]
        frames = torch.cat(chunks).numpy()
        expected = 0 if mode == "dense" else 2 * len(chunks)
        if (calls != expected).any() or frames.shape != (len(history), HORIZON, 64, 64) or frames.dtype != np.uint8:
            raise ValueError("Incomplete forecast or intervention")
    return frames


def run(previous, out, seed, domain):
    run_name = f"Known_s{seed}"
    exam = F.exam_for(domain, RECORDING)
    mark = F.E.fingerprint(exam)
    marks = {domain: {RECORDING: mark}}
    weights = F.digests(previous, run_name, STEP)
    raw, _, _ = F.load(previous, run_name, STEP, domain, RECORDING, marks, weights)
    known = raw["known"]
    e, s = exam.regular()
    np.testing.assert_array_equal(e, known["e"])
    np.testing.assert_array_equal(s, known["s"])
    primary = F.KINDS[domain][0]
    take = known["kinds"] == primary
    i = F.TICKS.index(HORIZON)
    dist = known["dist"][take, :, i]
    eligible = np.isfinite(dist)
    previous_hits = known["found"][take, :, i] & (dist <= 2)
    masks = fixed_masks()
    result = dict(seed=seed, domain=domain, target=primary, modes=MODES, e=e, s=s, step=STEP,
                  horizon=HORIZON, recording=exam.seed, frames_hash=mark, weights=weights,
                  random_mask=masks, group=GROUP, keep=[WIDTH, KEEP, KEEP, KEEP, WIDTH//2],
                  eligible=eligible, previous_hits=previous_hits, device=torch.cuda.get_device_name())
    history = torch.from_numpy(observed(exam, e, s)).cuda()
    fixed = torch.from_numpy(masks).cuda()
    rows = []
    with closing(F.adapter(previous, run_name, STEP, domain)) as reader:
        model = reader.model.cuda().eval()
        for mode in MODES:
            frames = forecast(model, history, mode, fixed)
            result[mode] = frames[:4].copy()
            result[mode+"_last"] = frames[:, -1].copy()
            row = readings(exam, e, s, frames[:, -1], domain)
            np.testing.assert_array_equal(np.isfinite(row["dist"]), eligible)
            if (row["found"] & ~eligible).any():
                raise ValueError("Unavailable object was detected")
            rows.append(row)
    for key in rows[0]:
        result[key] = np.stack([row[key] for row in rows])
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"hidden_{seed}_{domain}.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **result)
    tmp.replace(path)
    # Original CPU and dense GPU forecasts can differ at rounding boundaries.
    print(run_name, domain, "eligible", int(eligible.sum()), "previous", int(previous_hits.sum()),
          "dense disagreements", int((previous_hits != result["hits"][0]).sum()), flush=True)
    for mode, row in zip(MODES, rows):
        print(mode, int(row["hits"].sum()), f'{100*row["hits"].sum()/eligible.sum():.4f}%',
              "missing", int((eligible & ~row["found"]).sum()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, choices=(1, 2))
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    for domain in F.ROUTES:
        run(args.previous, args.out, args.seed, domain)
