"""Task 00286. Two observationally identical inputs can require opposite answers."""
from functools import partial

import numpy as np

import stream_data
from shift_data import render


ARMS = ("Visible", "Hidden")
BLOCKS = (20, 40, 28, 40)


def change(batch, kind, hidden):
    if not hidden or kind != "N":
        return batch
    x = batch.copy()
    x[:, :4] = render(np.full((1, 4, 16), 4, np.uint8))
    return x


def train(kind, hidden):
    for batch in stream_data.train(kind):
        yield change(batch, kind, hidden)


def test(kind, hidden):
    for history, target in stream_data.test(kind):
        yield change(history, kind, hidden), target


def order():
    """Return a permutation of the open set in the order outcomes become available."""
    sizes = (896, 896, 512, 1024, 1536, 1536, 1536)
    base = sum(sizes[:4])
    ids = list(range(base))
    row = 0
    for _ in stream_data.GAPS:
        for pairs in BLOCKS:
            for offset in (0, 3072, 1536):  # R, S, N
                start = base + offset + row
                ids.extend(range(start,start+2*pairs))
            row += 2*pairs
    if sorted(ids) != list(range(sum(sizes))):
        raise ValueError("Non-permutation of the open set")
    return np.array(ids, dtype=np.int64)


def prepare(cache, vision, parent, source):
    import json
    import torch
    import stream_cache

    torch.use_deterministic_algorithms(True)
    cache.mkdir(parents=True)
    manifest = {}
    for arm in ARMS:
        hidden = arm == "Hidden"
        stream_cache.prepare(cache/arm, vision, parent, source,
                             train=partial(train, hidden=hidden), test=partial(test, hidden=hidden),
                             references={"test_N":"test_R"} if hidden else None)
        manifest[arm] = json.loads((cache/arm/"manifest.json").read_text())
    for k,value in manifest["Visible"].items():
        if (manifest["Hidden"][k] != value) != (k in ("train_N", "test_N")):
            raise ValueError("Only N should differ between streams")
    (cache/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache","vision","parent","source"):
        parser.add_argument("--"+key,type=Path,required=True)
    prepare(**vars(parser.parse_args()))
