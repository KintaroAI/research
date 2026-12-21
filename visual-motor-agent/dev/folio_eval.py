"""Task 00239. Freeze one predictor on character-at-a-time or full-page video.

Without --tables, reconstruct the true future optically and forecast from the
observed history alone. With --tables, read saved pixels and score on CPU.
Both modes check any existing files, and --verify requires all files to exist.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

import folio_data as D
import shared_vision
from printed_read import BLANK, HORIZONS, WHITESPACE, read
from world.printed_world import corpus as characters


ROWS, BATCH = 512, 64


def archive(path, value, verify):
    """A restart must reproduce each existing artifact, even outside --verify."""
    array = path.suffix == ".npy"
    if verify or path.exists():
        if array:
            original = np.load(path, mmap_mode="r", allow_pickle=False)
            match = original.dtype == value.dtype and np.array_equal(original, value)
        else:
            match = json.loads(path.read_text()) == value
        if not match:
            raise ValueError(f"Different archived values in {path}")
        return
    # Publish only complete files. A second process can never replace an existing file.
    with NamedTemporaryFile(dir=path.parent, prefix=path.name+".") as f:
        if array:
            np.save(f, value, allow_pickle=False)
        else:
            f.write((json.dumps(value, indent=2, allow_nan=False)+"\n").encode())
        f.flush()
        os.link(f.name, path)


def exam(folder, arm, corpus, verify, optical_only):
    data = D.exam(arm, corpus)
    width = D.WIDTH[arm]
    hashes = {}
    for key, n in (("history", 24), ("future", 32)):
        x = data[key]
        if x.shape != (ROWS, n, 64, 64) or x.dtype != np.uint8:
            raise ValueError(f"Expected {n} byte frames per {key}")
        hashes[key+"_sha256"] = hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
    if not optical_only:
        info = json.loads((folder / "info.json").read_text())
        if info["history_sha256"] != hashes["history_sha256"]:
            raise ValueError("Open histories differ from the registered inputs")
    for k, limit in (("truth", BLANK), ("cells", 16), ("last", BLANK)):
        a = data[k]
        shape = (ROWS,) if k == "last" else (ROWS, 32, width)
        if a.shape != shape or a.dtype.kind not in "iu" or (a < 0).any() or (a >= limit).any():
            raise ValueError(f"Invalid exam {k}")
    if width == 16 and not (data["cells"] == np.arange(16)).all():
        raise ValueError("Expected full pages in reading order")
    archive(folder / "exam.json", hashes, verify)
    return data


@torch.inference_mode()
def pixels(codec, frames, predictor=None):
    """Only the optical control sees future pixels. Rollouts feed back two codes per block."""
    n = 32 if predictor is None else 24
    if frames.shape[1:] != (n, 64, 64) or frames.dtype != torch.uint8:
        raise ValueError(f"Expected {n} input frames")
    z = codec.codes(frames)
    if predictor is None:
        video = codec.paint(z)
    else:
        blocks = []
        for _ in range(4):
            nxt = z[:, -1:] + predictor.ahead_block(z)
            blocks.append(codec.paint(nxt))
            z = torch.cat((z[:, 2:], nxt), dim=1)
        video = torch.cat(blocks, dim=1)
    if video.shape != (len(frames), 32, 64, 64) or not torch.isfinite(video).all():
        raise ValueError("Invalid decoded video")
    return (video*255.).round().clamp_(0, 255).byte()


def evaluate(out, arm, corpus, vision, verify=False, optical_only=False, device="cuda"):
    folder = out / arm
    data = exam(folder, arm, corpus, verify, optical_only)

    def save(key, frames, codec, predictor=None):
        video = np.empty((ROWS, 32, 64, 64), np.uint8)
        for i in range(0, ROWS, BATCH):
            batch = torch.from_numpy(frames[i:i+BATCH]).to(device)
            video[i:i+BATCH] = pixels(codec, batch, predictor).cpu().numpy()
        archive(folder / (key+".npy"), video, verify)
        print(arm, key, video.shape, flush=True)

    save("optical", data["future"], shared_vision.load(device, folder=vision))
    if not optical_only:
        from folio_train import restore
        for tick in D.SAVES:
            codec, predictor = restore(out, arm, tick, vision, device)
            save(f"forecast_{tick}", data["history"], codec, predictor)


def decode(images, cells):
    """Read each requested cell once without duplicating the image per Page position."""
    if images.dtype != np.uint8 or images.shape != (*cells.shape[:2], 64, 64):
        raise ValueError("Expected one byte image for each exam frame")
    ids, clear = np.empty(cells.shape, np.uint8), np.empty(cells.shape, bool)
    for i in range(0, len(images), BATCH):
        chunk = slice(i, i+BATCH)
        frames = images[chunk].reshape(-1, 64, 64)
        for j in range(cells.shape[-1]):
            positions = cells[chunk, :, j]
            labels, flags = read(frames, positions.ravel(), 16)
            ids[chunk, :, j] = labels.reshape(positions.shape)
            clear[chunk, :, j] = flags.reshape(positions.shape)
    return ids, clear


def baselines(train, data):
    """Forecast by character offset, advancing the bigram without fresh observations."""
    cells = data["cells"]
    last = data["history"][:, -1:]
    # Read the entire final observed page once, then look up the corresponding target cells.
    labels, flags = decode(last, np.broadcast_to(np.arange(16), (len(last), 1, 16)))
    rows = np.arange(len(last))[:, None, None]
    copied = labels[:, 0][rows, cells]
    clear = flags[:, 0][rows, cells]
    yield "copy", copied, clear

    source = train.astype(np.int64, copy=False)
    frequency = np.bincount(source, minlength=BLANK) / len(source)
    canonical = np.ones(cells.shape, bool)
    yield "frequency", np.full(cells.shape, frequency.argmax(), np.uint8), canonical
    counts = np.bincount(source[:-1]*BLANK+source[1:], minlength=BLANK**2).reshape(BLANK, BLANK)
    totals = counts.sum(1, keepdims=True)
    transition = np.broadcast_to(frequency, counts.shape).copy()
    np.divide(counts, totals, where=totals > 0, out=transition)
    choices = np.empty((BLANK, cells.shape[1]*cells.shape[2]), np.uint8)
    distribution = transition
    for step in range(choices.shape[1]):
        if step:
            distribution = distribution @ transition
        # Nearly tied probabilities can round differently under repeated multiplication.
        # Use printed_baselines' multiplication order for just those ambiguous horizons.
        top = np.partition(distribution, -2, axis=1)[:, -2:]
        scores = (np.linalg.matrix_power(transition, step+1) if (top[:, 1]-top[:, 0] < 1e-12).any()
                  else distribution)
        choices[:, step] = scores.argmax(1)
    yield "bigram", choices[data["last"]].reshape(cells.shape), canonical


def counts(truth, answer, clear, whole):
    """Integer counts. Whole-frame tests require every newly printed cell to pass."""
    hit = truth == answer
    other = ~np.isin(truth, WHITESPACE)
    row = dict(total=truth.size, correct=int(hit.sum()), clear_correct=int((hit & clear).sum()),
               nonspace=int(other.sum()), nonspace_correct=int((other & hit).sum()),
               nonspace_clear_correct=int((other & hit & clear).sum()),
               blank=int((answer == BLANK).sum()), clear=int(clear.sum()))
    if whole:
        exact, legible = hit.all(-1), clear.all(-1)
        row.update(frame_total=exact.size, frame_correct=int(exact.sum()),
                   frame_clear=int(legible.sum()), frame_clear_correct=int((exact & legible).sum()))
    return row


def score(truth, ids, clear):
    """Separate same-character offsets from same-frame offsets and pooled intervals."""
    if ids.shape != truth.shape or clear.shape != truth.shape or clear.dtype != bool:
        raise ValueError("Missing decoded positions")
    result = {}
    for key in ("characters", "frames"):
        whole = key == "frames"
        arrays = (truth, ids, clear)
        if not whole:
            arrays = tuple(x.reshape(len(x), -1) for x in arrays)
        groups = {str(h): slice(h-1, h) for h in HORIZONS}
        groups.update({f"first_{n}": slice(n) for n in ((8,) if whole else (8, 16, 32))})
        result[key] = {group: counts(*(x[:, span] for x in arrays), whole=whole)
                       for group, span in groups.items()}
    return result


def readings(folder, data, train, saves, verify):
    rows = {}

    def append(source, ids, clear):
        archive(folder / f"{source}_ids.npy", ids, verify)
        archive(folder / f"{source}_clear.npy", clear, verify)
        rows[source] = score(data["truth"], ids, clear)
        print(folder.name, source, "first character", rows[source]["characters"]["1"], flush=True)

    for entry in baselines(train, data):
        append(*entry)
    for source in ("optical", *(f"forecast_{t}" for t in saves)):
        images = np.load(folder / f"{source}.npy", mmap_mode="r", allow_pickle=False)
        append(source, *decode(images, data["cells"]))
    return rows


def tables(out, corpus, verify=False, optical_only=False):
    """CPU-only counts and decoded answers. Only matched offsets compare the same text."""
    train = characters("train", corpus)
    saves = [] if optical_only else list(D.SAVES)
    result = dict(saves=saves, arms={})
    paired = None
    for arm in D.ARMS:
        folder = out / arm
        data = exam(folder, arm, corpus, verify, optical_only)
        shared = [data[k] for k in ("starts", "recordings", "last")]
        shared.append(data["truth"].reshape(ROWS, -1)[:, :32].copy())
        if paired is not None and any(not np.array_equal(a, b) for a, b in zip(paired, shared, strict=True)):
            raise ValueError("Unpaired validation passages")
        paired = shared
        result["arms"][arm] = readings(folder, data, train, saves, verify)
        del data
    target = "optical.json" if optical_only else "summary.json"
    archive(out / target, result, verify)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--vision", type=Path)
    parser.add_argument("--arm", choices=D.ARMS)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--optical-only", action="store_true")
    parser.add_argument("--tables", action="store_true")
    args = parser.parse_args()
    if args.tables:
        if args.arm is not None:
            parser.error("--tables always scores both arms")
        tables(args.out, args.corpus, args.verify, args.optical_only)
    else:
        if args.vision is None or args.arm is None:
            parser.error("Forecasts and optical reconstructions require --vision and --arm")
        torch.use_deterministic_algorithms(True)
        evaluate(args.out, args.arm, args.corpus, args.vision, args.verify, args.optical_only)
