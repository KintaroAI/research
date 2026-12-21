"""Task 00236. Recount the visual-width screen on CPU without using its evaluator."""
import argparse
import hashlib
import math
from pathlib import Path
import re
from statistics import fmean

import numpy as np
import torch

from challenge_check import compare, read, require
import composite_world
import latent_wm
from pages_check import OPEN, motion_reference
from width_train import load
import wm_measures
from world.printed_glyphs import ALPHABET, BACKGROUND, INK, glyphs
from world.printed_world import CORPUS_SHA256


WIDTHS = (16, 32, 64, 128)
DOMAINS = ("court", "discs", "text")
BLANK = len(ALPHABET)
TILES = np.vstack([glyphs(16), np.full((1, 16, 16), BACKGROUND, np.uint8)])


def digest(data):
    return hashlib.sha256(data).hexdigest()


def draws():
    """Rank the 497 legal starts in each episode, then skip its three forbidden starts."""
    ranks = np.random.Generator(np.random.PCG64([1, 234])).integers(64*497, size=(40000, 3, 16))
    return ranks + 3*(ranks//497)


def log_check(path, losses, prefix=""):
    """Optional captured stdout, with rounded float32 means for every 1,000 steps."""
    if not path.exists():
        return
    lines = re.findall(r"^"+prefix+r"(\d+) \[([^\]]+)\]", path.read_text(), re.MULTILINE)
    require([int(t) for t, _ in lines] == list(range(1000, len(losses)+1, 1000)), (path, prefix, "Steps"))
    recorded = [[float(x) for x in row.split()] for _, row in lines]
    means = losses.reshape(-1, 1000, 3).mean(1, dtype=np.float64)
    np.testing.assert_allclose(recorded, means, rtol=1.e-6, atol=6.e-9, err_msg=str(path))


@torch.inference_mode()
def initial_loss(config, inputs):
    """Frozen seed-1 forward on the first 48 clips. No gradient or optimizer."""
    torch.manual_seed(1)
    net = latent_wm.Model(config).eval().requires_grad_(False)
    x = torch.from_numpy(inputs.reshape(48, 4, 64, 64)).float()/255
    y = net.hand(net.eye(x)).numpy().reshape(inputs.shape)
    truth = inputs.astype(np.float64)/255
    weights = 1 + 8*np.ptp(truth, axis=2, keepdims=True)
    axes = (1, 2, 3, 4)
    return (((y-truth)**2)*weights).sum(axes)/(4*weights.sum(axes))


def training(vision, out, cache, models):
    starts = draws()
    ref = read(vision / "vision.json")
    frames = ref["frames"]
    if cache is not None:
        clips = []
        for name, first in zip(DOMAINS, starts[0], strict=True):
            tape = np.load(cache / f"{name}.npy", mmap_mode="r")
            require(tape.shape == (32000, 64, 64) and tape.dtype == np.uint8
                    and digest(tape) == frames[name], (name, "Training frames"))
            clips.append(tape[first[:, None]+np.arange(4)])
        inputs = np.stack(clips)
    common = dict(seed=1, domains=list(DOMAINS), cell=16, frames=frames, starts=digest(starts))
    for width, net in models.items():
        folder = vision if width == 64 else out / f"W{width}"
        saves = [10000, 20000, 30000, 40000] if width == 64 else [40000]
        info = read(folder / "vision.json")
        expected = dict(**common, model=dict(ref["model"], code=width), saves=saves,
                        parameters=sum(p.numel() for p in net.parameters()))
        compare(expected, {k: info[k] for k in expected}, str(folder))
        require(net.cfg == expected["model"] and not net.training and net.grid == net.clip == 4
                and not hasattr(net, "predictor") and all(not p.requires_grad and p.device.type == "cpu"
                                                        for p in net.parameters()), (folder, "Frozen vision"))
        np.testing.assert_array_equal(np.load(folder / "starts.npy"), starts, strict=True)
        loss = np.load(folder / "losses.npy")
        require(loss.shape == (40000, 3) and loss.dtype == np.float32
                and np.isfinite(loss).all() and (loss >= 0).all(), (folder, "Loss trace"))
        if cache is not None:
            np.testing.assert_allclose(initial_loss(net.cfg, inputs), loss[0], rtol=2.e-6, atol=1.e-7)
        if width == 64:
            log_check(vision / "train.log", loss)
            parity = out / "parity.log"
            if parity.exists():
                log_check(parity, loss[:1000], "64 ")
                require("Matched 1,000 updates of all three reference losses exactly" in parity.read_text(),
                        "Missing width 64 replay confirmation")
        else:
            log_check(out / "train.log", loss, f"{width} ")
    return dict(**common, updates=len(starts), clips=starts.size)


@torch.inference_mode()
def reconstruct(net, clips):
    """Bypass the model wrapper. Process the entire four-frame clip as input channels."""
    require(clips.ndim == 4 and clips.shape[1:] == (4, 64, 64) and clips.dtype == np.uint8, "Clip format")
    images = np.empty_like(clips)
    for i in range(0, len(clips), 64):
        latent = net.eye(torch.from_numpy(clips[i:i+64]).float()/255)
        result = net.hand(latent).numpy()
        require(np.isfinite(result).all(), "Invalid decoder output")
        images[i:i+64] = np.rint(result*255).clip(0, 255).astype(np.uint8)
    return images


def edges(truth, decoded):
    """Weight each pixel by the number of incident reference edges.

    For directed contrast a higher endpoint earns +1 and a lower endpoint
    earns -1. The unsigned count retains multiplicity even when signs cancel.
    """
    require(truth.shape == decoded.shape and truth.ndim == 4 and truth.shape[1] == 4
            and truth.dtype == decoded.dtype == np.uint8, "Paired four-frame clips")
    contrast = aligned = sse = edge_sse = count = 0
    for i in range(0, len(truth), 64):
        x = truth[i:i+64].astype(np.int16)
        y = decoded[i:i+64].astype(np.int16)
        degree = np.zeros(x.shape, np.int8)
        signs = np.zeros_like(degree)
        for axis in (-2, -1):
            row, n, sign = (a.swapaxes(-1, axis) for a in (x, degree, signs))
            gap = row[..., 1:]-row[..., :-1]
            up, down = gap >= 32, gap <= -32
            delta = up.astype(np.int8)-down
            n[..., :-1] += up | down
            n[..., 1:] += up | down
            sign[..., :-1] -= delta
            sign[..., 1:] += delta
        sq = np.square(x-y, dtype=np.int32)
        sse += int(sq.sum())
        edge_sse += int((degree*sq).sum())
        count += int(degree.sum())
        contrast += int((signs*x).sum())
        aligned += int((signs*y).sum())
    require(count > 0 and count % 2 == 0 and contrast >= 16*count, "Reference edge count")
    return dict(clips=len(truth), frames=4*len(truth), pixels=truth.size, sse=sse, edge_sse=edge_sse,
                pairs=count//2, edge_pixels=count, aligned=aligned, contrast=contrast,
                rmse=math.sqrt(sse/truth.size), edge_rmse=math.sqrt(edge_sse/count),
                contrast_pct=100*aligned/contrast)


def objects(images, things):
    n = hits = lost = 0
    for obj in things:
        shift, gain = wm_measures.locate(images, obj)
        n += int(obj["ok"].sum())
        hits += int((obj["ok"] & (gain > 0) & ((shift**2).sum(1) <= 4)).sum())
        lost += int((obj["ok"] & (gain <= 0)).sum())
    return dict(n=n, hits=hits, held=hits/n, lost=lost/n, pictures=len({x.tobytes() for x in images}))


def motion(models, shared):
    readings = {w: {} for w in models}
    quality = {w: {} for w in models}
    for domain, target in (("court", "ball"), ("discs", "food")):
        originals, things = [], []
        for seed in OPEN:
            exam, positions, _ = motion_reference(shared, domain, seed)
            e, t = positions["episodes"], positions["origins"]+16
            originals.append(exam.frames[e[:, None], t[:, None]-np.arange(3, -1, -1)])
            things.append([obj for obj in exam.things(e, t) if obj["kind"] == target])
            require(len(things[-1]) == (1 if target == "ball" else 2), "Object count")
            del exam
        clips = np.concatenate(originals)
        for w, net in models.items():
            images = reconstruct(net, clips)
            quality[w][domain] = edges(clips, images)
            last = images[:, -1].reshape(4, 256, 64, 64)
            rows = {str(r): objects(x, y) for r, x, y in zip(OPEN, last, things, strict=True)}
            readings[w][target] = dict(recordings=rows, held=fmean(r["held"] for r in rows.values()),
                                       lost=fmean(r["lost"] for r in rows.values()))
    for row in readings.values():
        row["objects_pass"] = min(row["ball"]["held"], row["food"]["held"]) >= .9
    return readings, quality


def pages(labels):
    frames = np.empty((len(labels), 64, 64), np.uint8)
    page = np.empty((64, 64), np.uint8)
    for i, label in enumerate(labels):
        if i % 16 == 0:
            page.fill(BACKGROUND)
        y, x = divmod(i % 16, 4)
        page[16*y:16*y+16, 16*x:16*x+16] = TILES[label]
        frames[i] = page
    return frames


def classify(cells):
    """Exact squared distances using one paper cost and a correction at each ink pixel."""
    values = cells.reshape(-1, 256).astype(np.int32)
    paper = (values-BACKGROUND)**2
    ink = (values-INK)**2
    costs = paper.sum(1)[:, None] + (ink-paper) @ (TILES == INK).reshape(BLANK+1, 256).T
    minimum = costs.min(1)
    ids = costs.argmin(1)
    ids[(costs == minimum[:, None]).sum(1) != 1] = BLANK
    return ids, (ids < BLANK) & (25*minimum <= (16*(INK-BACKGROUND))**2)


def counts(frames, labels):
    index = np.arange(len(labels))
    y, x = divmod(index % 16, 4)
    ids, clear = classify(frames.reshape(-1, 4, 16, 4, 16)[index, y, :, x, :])
    hit = ids == labels
    other = ~np.isin(labels, (ALPHABET.index(" "), ALPHABET.index("\n")))
    return dict(total=len(labels), correct=int(hit.sum()), blank=int((ids == BLANK).sum()),
                clear=int(clear.sum()), clear_correct=int((clear & hit).sum()),
                nonspace=int(other.sum()), nonspace_correct=int((other & hit).sum()))


def lettering(net, prose, checkpoint):
    paper = np.full((1, 4, 64, 64), BACKGROUND, np.uint8)
    result = dict(codec=digest(checkpoint.read_bytes()))
    for name, images in (("raw", paper), ("codec", reconstruct(net, paper))):
        cells = images.reshape(4, 4, 16, 4, 16).swapaxes(2, 3)
        result[name+"_paper_false_marks"] = int((classify(cells)[0] != BLANK).sum())
    require(not result["raw_paper_false_marks"], "Unmarked paper")
    balanced = [(i+17*j) % BLANK for i in range(BLANK) for j in range(16)]
    for name, labels in (("balanced", np.array(balanced)), ("prose", prose)):
        frames = pages(labels)
        raw = counts(frames, labels)
        require(raw["clear_correct"] == len(labels), "Raw text control")
        by_phase = []
        for phase in range(4):
            indexes = np.arange(-phase, len(labels), 4)[:, None]+np.arange(4)
            valid = (indexes >= 0) & (indexes < len(labels))
            clips = np.full((*indexes.shape, 64, 64), BACKGROUND, np.uint8)
            clips[valid] = frames[indexes[valid]]
            predicted = reconstruct(net, clips)
            by_phase.append(counts(predicted[valid], labels))
            if name == "prose" and phase == 0:
                quality = edges(clips, predicted)
        totals = {k: sum(r[k] for r in by_phase) for k in raw}
        n = totals["total"]
        result[name] = dict(raw=raw, by_clip_offset=by_phase, total=totals, accuracy=totals["correct"]/n,
                            clear_accuracy=totals["clear_correct"]/n, legible=totals["clear"]/n)
    result["text_pass"] = not result["codec_paper_false_marks"] and min(
        result["balanced"]["accuracy"], result["prose"]["accuracy"]) >= .95
    return result, quality


def transfer(previous, models):
    source = previous / "Dense_s1"
    checkpoint = source / "60000.pt"
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    require((data["arm"], data["seed"], data["tick"]) == ("Dense", 1, 60000), "Transfer model")
    dense = latent_wm.Model(read(source / "info.json")["model"])
    dense.load_state_dict(data["state"])
    dense.eval().requires_grad_(False)
    exam = composite_world.Exam(1001, 3)
    fingerprint = digest(exam.frames)
    require(fingerprint == read(source / "exam.json")["inputs"][3], "Transfer recording")
    e = np.repeat(np.arange(16), 8)
    t = np.tile(np.arange(79, 465, 55), 16)
    clips = exam.frames[e[:, None], t[:, None]-np.arange(3, -1, -1)]
    scores = {str(k): edges(clips, reconstruct(m, clips)) for k, m in {**models, "Dense_s1": dense}.items()}
    return dict(recording=1001, assignment=3, frames_sha256=fingerprint, dense_sha256=digest(checkpoint.read_bytes()),
                scores=scores)


def selection(widths):
    errors = {int(w): row["mean_edge_rmse"] for w, row in widths.items() if row["passed"]}
    winner = min(errors, key=lambda w: (errors[w], w), default=None)
    near = sorted(w for w in errors if errors[w] <= 1.1*errors[winner])
    return dict(passing=sorted(errors), best=winner, within_10pct=near, recommended=min(near, default=None))


def main(out, vision, shared, previous, corpus, cache=None):
    actual = read(out / "width.json")
    models = {w: load(vision, out, w, tick=40000, device="cpu") for w in WIDTHS}
    inputs = training(vision, out, cache, models)
    compare(inputs, actual["training"], "training")
    print("Verified", inputs["clips"], "ordered clip draws per width and loss traces")
    raw = corpus.read_bytes()
    require(digest(raw) == CORPUS_SHA256, "Training text")
    prose = np.array([ALPHABET.index(c) for c in raw[:4096].decode("ascii")])
    readings, quality = motion(models, shared)
    widths = {}
    for w, net in models.items():
        path = (vision if w == 64 else out / f"W{w}") / "vision_40000.pt"
        text, quality[w]["text"] = lettering(net, prose, path)
        if w == 64:
            prior = read(vision / "letters.json")["checkpoints"]["40000"]
            for name in ("balanced", "prose"):
                compare(prior[name], {k: text[name][k] for k in prior[name]}, f"Original {name}")
            for name in prior.keys()-{"balanced", "prose"}:
                compare(prior[name], text[name], f"Original {name}")
            compare(read(vision / "objects.json")["scores"]["Learned_40000"], readings[w], "Original objects")
        with torch.inference_mode():
            code = net.eye(torch.zeros(1, 4, 64, 64))
        require(code.shape == (1, w, 4, 4) and code.dtype == torch.float32, (w, "Latent shape"))
        mean = fmean(quality[w][d]["edge_rmse"] for d in DOMAINS)
        passed = readings[w]["objects_pass"] and text["text_pass"]
        row = widths[str(w)] = dict(width=w, parameters=sum(p.numel() for p in net.parameters()),
                                   code_bytes=code.nbytes, objects=readings[w], text=text, edges=quality[w],
                                   passed=passed, mean_edge_rmse=mean)
        compare(row, actual["widths"][str(w)], f"Width {w}")
        print(w, "verified character, object and edge scores, mean edge RMSE", mean, "passed", passed)
    decision = selection(widths)
    compare(dict(widths=widths, decision=decision, training=inputs, transfer=transfer(previous, models),
                 edge_threshold=32, grid=4, clip_frames=4, original_bytes=16384), actual, "width.json")
    print("Verified square transfer, all summary fields and selection", decision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "vision", "shared", "previous", "corpus"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="Rehash training frames and verify initial forward losses")
    torch.set_num_threads(4)
    main(**vars(parser.parse_args()))
