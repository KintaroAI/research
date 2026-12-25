"""Task 00455. Independently check matched command textures and frozen feedback."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import boardvision_verify as vision
import cursor_check
from cursor_check import array, require
import manyblocks_verify as boards
import printed_train
from ratecontrol_check import exact, manifest, verified
import square_check
import visionloop_verify as loop

PARENT = "e9f5cb50bef93568462168c27cab434475370f953cf21aee794ee9db06774ba7"
ARMS = ("Off", "Uniform", "Speckled")
SIGMAS = (0, 25)
SAVES = (1, 2, 5, 10, 50, 100, 1000)
SHAPE = (792, 4, 64, 64)


def references(off, speckled, codes):
    """Fill the scheduled square, independent of the bright subset in the old command."""
    uniform = off.copy()
    for command, x in zip(square_check.CODES, range(8, 49, 10), strict=True):
        uniform[codes == command, :, 4:12, x:x+8] = 181
    return dict(Off=off, Uniform=uniform, Speckled=speckled)


def probes(out, parent, files):
    verified(parent, files, "samples.npz")
    original = boards.samples(parent, cursor_check.trials()[0][:180, :2])
    pairs = {k: original[k][792:].copy() for k in ("starts", "counts", "actions")}
    targets = references(original[0][:792], original[0][792:], pairs["actions"])
    # Draw the original two fields, discarding the old unlit one. Reuse the lit
    # field for the same scene at all eleven obstacle counts and in all arms.
    rng = np.random.default_rng(45407)
    draws = rng.standard_normal((144, 4, 64, 64), dtype=np.float32)[72:]
    noise = np.tile(25*draws, (11, 1, 1, 1))
    for name, target in targets.items():
        pairs[name+"_0"] = target
        pairs[name+"_25"] = np.rint(target+noise).clip(0, 255).astype(np.uint8)
    exact(pairs["Speckled_25"], original[25][792:], "archived noisy commands")
    with np.load(out/"samples.npz", allow_pickle=False) as f:
        require(set(f.files) == set(pairs), "Different sample fields")
        for k, v in pairs.items():
            exact(f[k], v, "sample "+k)
    print("Matched 792 layouts and all six conditions, including shared pre-clipping noise.", flush=True)
    return pairs


def texture(frames, codes):
    """Measure the assigned square even for unlit inputs or a wrong decoded command."""
    patches = np.stack([frames[:, :, 4:12, x:x+8] for x in range(8, 49, 10)], axis=1)
    selected = codes[:, None] == square_check.CODES
    require((selected.sum(1) == 1).all(), "Unknown assigned command")
    pixels = patches[selected].reshape(len(codes), 4, 64).astype(np.float64)
    mean = pixels.mean(-1)
    spread = np.sqrt((pixels*pixels).mean(-1)-mean*mean)
    change = np.abs(pixels[:, 1:]-pixels[:, :-1]).mean((1, 2))
    return dict(square_mean=mean.mean(1), square_std=spread.mean(1), square_change=change)


def scores(data, frames, row, codes, trace=None, good=None, tick=0):
    values = boards.check_saved(frames, data, row)
    if tick:
        for key in (*loop.COUNTS, *loop.FLAGS[:-1], *loop.DISTANCES[:2]):
            require(np.array_equal(values[key], trace[key][tick-1]), f"Readout mismatch at {tick} for {key}")
        boards.histories(row, data, trace, good, tick)
    measures = texture(frames, codes)
    for group, mask in boards.subsets(row, data):
        for key, x in measures.items():
            require(abs(group[key]-x[mask].mean()) < 1e-12, f"Different {key} at pass {tick}")
        if tick:
            strict = good["command"][:tick, mask] & ~trace["lit_below_threshold"][:tick, mask]
            loop.compare(group["history"]["strict_command"], loop.history(strict), "strict command")


def stability(good, lit):
    def kept(mask):
        initial = mask[0]
        return bool(initial.any() and 100*mask[-1, initial].sum() >= 99*initial.sum())

    checks = dict(boards=kept(good["board"]), commands=not lit.any() or kept(good["command"][:, lit]),
                  unlit=bool((~good["command"][-1, ~lit]).sum()*100 <= (~lit).sum()))
    return dict(stable=all(checks.values()), **checks)


def paired(uniform, speckled):
    code = 2*uniform.astype(np.uint8)+speckled
    neither, loss, win, both = np.bincount(code, minlength=4)
    return dict(both=int(both), win=int(win), loss=int(loss), neither=int(neither))


def compare_pairs(rows, samples, answers):
    a, b = answers["Uniform"], answers["Speckled"]
    for row, mask in boards.subsets(rows, samples):
        for key in ("endpoint", "uninterrupted"):
            expected = paired(a[key][mask], b[key][mask])
            loop.compare(row[key], expected, "paired "+key)
    gain = int(a["endpoint"].sum())-int(b["endpoint"].sum())
    return dict(gain=gain, improved=gain >= 40, commands=a["strict"],
                uninterrupted=bool(a["uninterrupted"].sum() >= b["uninterrupted"].sum()))


@torch.inference_mode()
def replay(model, source, expected):
    ids = 72*np.arange(11)
    ids = np.r_[ids, ids+71]
    code = model.codes(torch.from_numpy(source[ids]))
    require(code.shape == (22, 1, 64, 4, 4), "Latent shape changed")
    images = (model.paint(code)*255).round().clamp(0, 255).numpy()
    diff = np.abs(images-expected[ids])
    require(diff.max() <= 1, "CPU round trip differs")
    return float(diff.max()), float(diff.mean())


def archived_slice(arm, sigma):
    if arm == "Speckled":
        return slice(792, 1584)
    if arm == "Off" and sigma == 0:
        return slice(0, 792)
    return None


def compare_traces(t, path, take):
    with np.load(path, allow_pickle=False) as f:
        require(set(f.files) == set(t), "Changed archive fields")
        for key, value in t.items():
            exact(value, f[key][:, take], "vm439 trace "+key)


def compare_frames(images, parent, files, sigma, tick, take):
    path = (f"recon/Once_40000_{sigma}.npz" if tick == 1 else f"loop/Once_{sigma}_{tick}.npz")
    ref = boards.read(verified(parent, files, path))
    exact(images, ref[take], f"vm439 feedback at {tick}")


def run_arm(out, parent, files, arm, sigma, samples, model, summary, checks):
    codes = samples["actions"]
    actions = np.full_like(codes, b"?") if arm == "Off" else codes
    data = dict(starts=samples["starts"], counts=samples["counts"], target=samples[arm+"_0"], actions=actions)
    source = samples[f"{arm}_{sigma}"]
    rows = summary["arms"][arm][str(sigma)]
    scores(data, source, rows["0"], codes)
    lit = actions != b"?"
    with np.load(out/f"trace_{arm}_{sigma}.npz", allow_pickle=False) as f:
        t = dict(f)
    require(t["exact_frames"].shape == (1000, len(lit)), "Wrong trace length")
    loop.check_trace(t, data["target"], source, lit)
    good = loop.cohorts(t, lit)
    loop.compare(summary["stability"][arm][str(sigma)], stability(good, lit), "stability")
    take = archived_slice(arm, sigma)
    if take is not None:
        compare_traces(t, verified(parent, files, f"trace_Once_{sigma}.npz"), take)
    previous, last = source, 0
    for tick in SAVES:
        with np.load(out/f"frames/{arm}_{sigma}_{tick}.npz", allow_pickle=False) as f:
            require(f.files == ["frames"], "Wrong frame archive")
            frames = array(f["frames"], SHAPE, np.uint8, "saved images")
        scores(data, frames, rows[str(tick)], codes, t, good, tick)
        if take is not None and tick in boards.PASSES:
            compare_frames(frames, parent, files, sigma, tick, take)
        if tick <= 2:
            loop.transition(frames, previous, None if tick == 1 else source, t["change"][tick-1],
                            t["board_change"][tick-1], t["two_cycle"][tick-1])
            checks.append(replay(model, previous, frames))
        else:
            repeat = (t["change"][last-1] == 0) | (t["two_cycle"][last-1] & ((tick-last) % 2 == 0))
            require(np.array_equal(previous[repeat], frames[repeat]), "Inconsistent recurrence")
        previous, last = frames, tick
    print(arm, sigma, "matched scores, textures and histories.",
          "Matched vm439 snapshots and traces." if take is not None else "", flush=True)
    return dict(endpoint=good["board"][-1], uninterrupted=good["board"].all(0),
                strict=bool((good["command"] & ~t["lit_below_threshold"]).all()))


def verify(out, parent):
    files = manifest(parent, PARENT)
    verified(parent, files, "Once/vision_40000.pt")
    samples = probes(out, parent, files)
    summary = json.loads((out/"summary.json").read_text())
    loop.compare(summary, dict(number=440, threshold=114.375), "metadata")
    model = printed_train.vision("cpu").eval().requires_grad_(False)
    vision.weights(parent/"Once", "Once", 40000, model)
    checks = []
    useful = True
    for sigma in SIGMAS:
        answers = {arm: run_arm(out, parent, files, arm, sigma, samples, model, summary, checks) for arm in ARMS}
        conditions = compare_pairs(summary["paired"][str(sigma)], samples, answers)
        loop.compare(summary["decision"]["conditions"][str(sigma)], conditions, "criteria")
        useful &= all(conditions[k] for k in ("improved", "commands", "uninterrupted"))
    require(summary["decision"]["useful"] == useful, "Inconsistent decision")
    print("Replayed", 22*len(checks), "one-step CPU reconstructions. Worst pixel and batch MAE",
          *np.max(checks, axis=0), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent"):
        parser.add_argument("--"+flag, type=Path, required=True)
    verify(**vars(parser.parse_args()))
