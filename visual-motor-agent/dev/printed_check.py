"""Task 00234. Frozen-codec reconstruction of printed pages. No learning."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from printed_read import counts, read
from twenty_model import initial
from world.printed_world import ALPHABET, BACKGROUND, BLANK, DEFAULT_CORPUS, corpus, render


def samples(cell, train):
    n = (64 // cell)**2
    pages = (np.arange(BLANK)[:, None] + 17 * np.arange(n)) % BLANK
    return dict(balanced=pages.flatten(), prose=train[:4096])


@torch.inference_mode()
def reconstruct(codec, frames, phase):
    """Put the first target frame in position 'phase' of its four-frame clip."""
    padded = np.pad(frames, ((phase, -(len(frames)+phase) % 4), (0, 0), (0, 0)),
                    constant_values=BACKGROUND)
    clips = torch.from_numpy(padded).view(-1, 4, 64, 64)
    decoded = []
    for batch in clips.split(64):
        pixels = codec.paint(codec.codes(batch))
        if not torch.isfinite(pixels).all():
            raise ValueError("Non-finite reconstruction")
        decoded.append((pixels * 255).round().clamp(0, 255).byte())
    return torch.cat(decoded).view(-1, 64, 64).numpy()[phase:phase+len(frames)]


def check(codec, cell, train):
    # Test all four temporal offsets for every printed character, including page cuts.
    scores = {}
    paper = np.full((4, 64, 64), BACKGROUND, np.uint8)
    for name, images in (("raw", paper), ("codec", reconstruct(codec, paper, 0))):
        cells = (64//cell)**2
        ids, _ = read(np.repeat(images, cells, axis=0), np.tile(np.arange(cells), 4), cell)
        scores[name+"_paper_false_marks"] = int((ids != BLANK).sum())
    for kind, codes in samples(cell, train).items():
        frames = render(codes, cell)
        ticks = np.arange(len(frames))
        raw = counts(codes, *read(frames, ticks, cell))
        assert raw["clear_correct"] == len(codes) and not scores["raw_paper_false_marks"]
        by_phase = []
        for phase in range(4):
            images = reconstruct(codec, frames, phase)
            by_phase.append(counts(codes, *read(images, ticks, cell)))
            if not phase and kind == "prose":
                last = (64//cell)**2 - 1
                example = np.hstack((frames[last], images[last]))
        total = {k: sum(s[k] for s in by_phase) for k in raw}
        scores[kind] = dict(raw=raw, by_clip_offset=by_phase, total=total)
    return scores, example


def main(previous, path, out):
    out.mkdir(parents=True, exist_ok=True)
    train = corpus("train", path)
    results, thumbnails = {}, []
    for seed in (1, 2):
        codec, _, _, digest = initial(previous, "Solo", seed, "cpu")
        for cell in (8, 16):
            scores, image = check(codec, cell, train)
            results[f"s{seed}_{cell}"] = dict(codec=digest, **scores)
            thumbnails.append(image)
            print(seed, cell, scores["balanced"]["total"], scores["prose"]["total"])
    (out / "codec.json").write_text(json.dumps(results, indent=2, sort_keys=True)+"\n")
    picture = np.vstack(thumbnails)
    Image.fromarray(picture).resize((384, 768), resample=Image.Resampling.NEAREST).save(out / "codec.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    args = p.parse_args()
    main(args.previous, args.corpus, args.out)
