"""Task 00240. Independent CPU audit of seven-tick pages against vm-00224.

Rebuild inputs from text, decode the archived images, and compare every
reported count. Replay a sample at each age using the saved weights. This
module reads artifacts without importing either the trainer or evaluator.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import folio_check as F
from folio_check import require


AGES = tuple(range(7))
SAMPLE = (128*np.arange(4)[:, None] + [0, 37, 82, 127]).ravel()
TICKS = 48000


def pages(ids):
    """Draw complete pages by placing each character at its own fixed location."""
    require(ids.shape[-1] == 16 and ids.max() < F.BLANK and ids.min() >= 0, "Invalid source text")
    frames = np.empty((*ids.shape[:-1], 64, 64), np.uint8)
    for cell in range(16):
        row, col = divmod(cell, 4)
        frames[..., 16*row:16*row+16, 16*col:16*col+16] = F.LETTERS[ids[..., cell]]
    return frames


def episodes(train):
    """Advance through the source once. Only the final displayed page is cut short."""
    n = (TICKS+6)//7
    passage = train[200000:200000+16*n]
    require(len(passage) == n*16, "Training would cross the split")
    images = pages(passage.reshape(-1, 16))
    sequence = np.repeat(np.arange(n), 7)[:TICKS]
    for indices in sequence.reshape(-1, 500):
        yield images[indices]


def training(folder, train, model, history_hash):
    info = json.loads((folder / "info.json").read_text())
    expected = dict(arm="Hold7", seed=1, width=16, hold=7, offset=200000, frames=TICKS,
                    base_sha256=F.SHA256, initial_sha256=F.INITIAL, history_sha256=history_hash,
                    lr=3e-5, model=model.cfg, parameters=F.PARAMETERS, saves=list(F.SAVES))
    for key, value in expected.items():
        require(info[key] == value, f"Unexpected training metadata for {key}")
    with np.load(folder / "training.npz", allow_pickle=False) as f:
        starts, losses, hashes = f["starts"], f["losses"], f["sha256"]
    expected = np.arange(48000, dtype=np.int64).reshape(96, 500)[:, :469].ravel()
    np.testing.assert_array_equal(starts, expected, strict=True)
    require(losses.dtype == np.float32 and losses.shape == (45024, 2)
            and np.isfinite(losses).all() and (losses >= 0).all(), "Invalid training losses")
    require(hashes.dtype == np.uint8 and hashes.shape == (96, 32), "Invalid input hashes")
    stream = hashlib.sha256()
    prefixes, probes = {0: stream.hexdigest()}, {}
    for i, (frames, expected) in enumerate(zip(episodes(train), hashes, strict=True)):
        require(hashlib.sha256(frames).digest() == expected.tobytes(), f"Different training episode {i}")
        stream.update(frames)
        if i*500 in F.SAVES:
            probes[i*500] = frames[:32].copy(), losses[i*469]
        if (i+1)*500 in F.SAVES:
            prefixes[(i+1)*500] = stream.hexdigest()
    return prefixes, probes


def phase_indices(age):
    """Index seven consecutive pages, with the first unseen page at index 5."""
    require(age in AGES, "Expected a page age between 0 and 6")
    times = np.arange(-23, 9)
    onset = 7-age
    return 5 + (times-onset)//7


def phase_inputs(text, sample):
    """Retain only the rows needed for CPU replay, hashing the entire exam by age."""
    images = pages(text)
    histories, futures = [], []
    past_hash, next_hash = hashlib.sha256(), hashlib.sha256()
    for age in AGES:
        index = phase_indices(age)
        past = np.take(images, index[:24], axis=1)
        future = np.take(images, index[24:], axis=1)
        past_hash.update(past)
        next_hash.update(future)
        histories.append(past[sample])
        futures.append(future[sample])
    stamps = dict(history_sha256=past_hash.hexdigest(), future_sha256=next_hash.hexdigest())
    return stamps, np.stack(histories), np.stack(futures)


def exam(folder, previous, val):
    """Use the original validation offsets and verify both sets of input hashes."""
    starts, _ = F.positions()
    text = val[starts[:, None]+np.arange(-80, 32)].reshape(512, 7, 16)
    stamps, history, future = phase_inputs(text, SAMPLE)
    require(stamps == json.loads((folder / "exam.json").read_text()), "Hold7 exam input mismatch")
    # Recompute the previous exam hashes in recording order, with one page per tick.
    past_hash, next_hash = hashlib.sha256(), hashlib.sha256()
    for first in np.split(starts, 4):
        source = val[first[:, None]+np.arange(-384, 512)].reshape(128, 56, 16)
        past_hash.update(pages(source[:, :24]))
        next_hash.update(pages(source[:, 24:]))
    old = dict(history_sha256=past_hash.hexdigest(), future_sha256=next_hash.hexdigest())
    require(old == json.loads((previous / "Page" / "exam.json").read_text()), "Wrong vm-00224 pairing")
    return text[:, 4], text[:, 5], history, future, stamps["history_sha256"]


def counts(target, guess, clear):
    """Tabulate individual characters, with complete-page tests on 16 cells only."""
    require(target.shape == guess.shape == clear.shape and target.shape[-1] in (8, 16), "Unexpected mask")
    row = F.counts(target, guess, clear, target.shape[-1] == 16)
    histogram = np.bincount(guess.ravel(), minlength=F.BLANK+1)
    row.update(mode_id=int(histogram.argmax()), mode_count=int(histogram.max()))
    return row


def joint(old, new):
    """Paired margins count the same position once for every age included."""
    both = int(np.logical_and(old, new).sum())
    before = int(np.broadcast_to(old, new.shape).sum())
    now = int(new.sum())
    return dict(both=both, new_only=now-both, old_only=before-both, neither=new.size-before-now+both)


def table(old_page, new_page, previous, current, clear, width):
    """The +1 target remains the old page except at age six. +7 is always unseen."""
    seen, unseen = old_page[:, :width], new_page[:, :width]
    old_ids, old_clear = (x[:, :width] for x in previous)
    old_hits = old_ids == unseen
    group = dict(previous=counts(unseen, old_ids, old_clear), ages={})
    first = np.stack([seen]*6 + [unseen])
    for h, indices in (("plus1", [0]*7), ("onset", range(6, -1, -1)), ("plus7", [6]*7)):
        truth = first if h == "plus1" else np.broadcast_to(unseen, first.shape)
        predicted, legible = [], []
        for age, i in enumerate(indices):
            answer, readable = current[age, :, i, :width], clear[age, :, i, :width]
            row = group["ages"].setdefault(str(age), {})
            row[h] = counts(truth[age], answer, readable)
            predicted.append(answer)
            legible.append(readable)
            if h == "plus7":
                row["paired"] = joint(old_hits, answer == unseen)
        group[h] = counts(truth, np.stack(predicted), np.stack(legible))
    group["paired"] = joint(old_hits, current[:, :, 6, :width] == unseen)
    return group


def previous_page(previous, name, last, truth, old_summary):
    """Read vm-00224's first forecast page from the original pixels and verify its records."""
    folder = previous / "Page"
    if name == "copy":
        ids, clear = last, np.ones_like(last, bool)
    else:
        pixels = np.load(folder / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        require(pixels.shape == (512, 32, 64, 64) and pixels.dtype == np.uint8, f"Invalid vm-00224 {name}")
        cells = np.broadcast_to(np.arange(16), (512, 1, 16))
        ids, clear = (a[:, 0] for a in F.read_pixels(pixels[:, :1], cells))
    for key, array in (("ids", ids), ("clear", clear)):
        path = folder / f"{name}_{key}.npy"
        archived = np.load(path, allow_pickle=False)
        np.testing.assert_array_equal(archived[:, 0], array, strict=True, err_msg=str(path))
    require(F.counts(truth, ids, clear, True) == old_summary[name]["frames"]["1"],
            f"Changed vm-00224 Page +1 counts for {name}")
    require(F.counts(truth[:, :8], ids[:, :8], clear[:, :8], False)
            == old_summary[name]["characters"]["first_8"], f"Changed vm-00224 first eight counts for {name}")
    return ids, clear


def controls(train, last, truth, old_summary):
    frequent, marginal = F.chains(train)
    expected = {}
    for name, answers in (("frequency", np.full_like(last, frequent)), ("bigram", marginal[last[:, -1], :16])):
        clear = np.ones_like(answers, bool)
        require(F.counts(truth, answers, clear, True) == old_summary[name]["frames"]["1"],
                f"Changed vm-00224 control {name}")
        expected[name] = {label: counts(truth[:, :w], answers[:, :w], clear[:, :w])
                          for label, w in (("page", 16), ("first_8", 8))}
    return expected


@torch.inference_mode()
def replay(model, inputs, images, optical):
    """Each sample consumes 24 prior frames, or the eight true frames in the optical control."""
    errors = []
    for age, block in enumerate(inputs):
        batch = torch.from_numpy(block)
        if optical:
            computed = (model.paint(model.codes(batch))*255).round().clamp(0, 255).byte()
        else:
            computed = model.dream(batch, 8)
        delta = images[age, SAMPLE].astype(np.float64) - computed.numpy()
        errors.append(float(np.sqrt(np.mean(delta**2))))
    require(max(errors) < (.25 if optical else 1.), f"Sampled CPU replay RMSE by age {errors}")
    return max(errors)


def read_pixels(folder, name, model, inputs):
    images = np.load(folder / f"{name}.npy", mmap_mode="r", allow_pickle=False)
    require(images.shape == (7, 512, 8, 64, 64) and images.dtype == np.uint8, f"Bad pixels for {name}")
    worst = replay(model, inputs, images, name == "optical")
    cells = np.broadcast_to(np.arange(16), (512, 8, 16))
    answers = [F.read_pixels(phase, cells) for phase in images]
    ids, clear = (np.stack(rows) for rows in zip(*answers, strict=True))
    print(name, "all ages decoded, largest sampled CPU replay RMSE", round(worst, 5), flush=True)
    return ids, clear


def verify(path, saves, baselines, sources):
    summary = json.loads(path.read_text())
    require(set(summary) == {"saves", "ages", "controls", "sources"}
            and summary["saves"] == list(saves) and summary["ages"] == list(AGES),
            f"Wrong metadata in {path}")
    require(summary["controls"] == baselines, f"Wrong symbolic controls in {path}")
    expected = {"copy", "optical", *(f"forecast_{t}" for t in saves)}
    require(summary["sources"].keys() == expected, f"Wrong sources in {path}")
    for key in expected:
        require(summary["sources"][key] == sources[key], f"Wrong scores or paired outcomes for {key}")


def check(out, previous, vision, corpus, optical_only=False):
    folder = out / "Hold7"
    train, val = F.corpus_ids(corpus)
    model = F.initial(vision)
    last, target, past, future, digest = exam(folder, previous, val)
    saved = json.loads((previous / "summary.json").read_text())
    require(saved["saves"] == list(F.SAVES), "Wrong vm-00224 checkpoints")
    reference = saved["arms"]["Page"]
    baselines = controls(train, last, target, reference)
    saves = () if optical_only else F.SAVES
    if saves:
        prefixes, probes = training(folder, train, model, digest)
        old = previous / "Page"
        old_hash = json.loads((old / "exam.json").read_text())["history_sha256"]
        old_prefixes, _ = F.training(old, train, model, old_hash)
    sources = {}
    fingerprints = old_fingerprints = None
    for key in ("copy", "optical", *saves):
        if key == "copy":
            ids = np.broadcast_to(last[None, :, None, :], (7, 512, 8, 16))
            clear = np.ones_like(ids, bool)
            name = key
        elif key == "optical":
            name = key
            ids, clear = read_pixels(folder, name, model, future)
        else:
            name = f"forecast_{key}"
            weights, fingerprints = F.checkpoint(folder, key, prefixes[key], fingerprints)
            _, old_fingerprints = F.checkpoint(old, key, old_prefixes[key], old_fingerprints)
            require((fingerprints == old_fingerprints) == (key == 0), "Unexpected equality of predictor states")
            torch.nn.utils.vector_to_parameters(weights, model.predictor.parameters())
            if key in probes:
                F.loss_probe(model, *probes[key])
            ids, clear = read_pixels(folder, name, model, past)
        old_result = previous_page(previous, name, last, target, reference)
        sources[name] = {k: table(last, target, old_result, ids, clear, w)
                         for k, w in (("page", 16), ("first_8", 8))}
        page = sources[name]["page"]
        print(name, "Hold7 +7 correct", page["plus7"]["correct"], "of", page["plus7"]["total"],
              "Page +1 correct", page["previous"]["correct"], "of", page["previous"]["total"], flush=True)
    if optical_only or (out / "optical.json").exists():
        verify(out / "optical.json", (), baselines, sources)
    if saves:
        verify(out / "summary.json", saves, baselines, sources)
        print("Verified training inputs, 45,024 updates, initialization, clocks, moments and sampled losses.")
    print("Verified paired pages, all seven ages, optical control, raw glyphs and every reported count.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "previous", "vision", "corpus"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--optical-only", action="store_true")
    torch.set_num_threads(2)
    check(**vars(parser.parse_args()))
