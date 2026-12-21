"""Tasks 00241–00243. Read rotating pages from saved pixels on CPU.

Match +7 at every checkpoint with the same test at its own checkpoint zero.
At +1 the last observed page persists for ages 0 through 5. The fixed controls
always copy that page or rotate it once, regardless of when the change arrives.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import folio_eval as F
from shift_data import LETTERS, exam
from world.printed_world import ALPHABET


STARTS = 128
AGES = tuple(range(7))
VIEWS = ("plus7", "onset", "plus1")
GLYPHS = np.array([ALPHABET.index(c) for c in LETTERS], np.uint8)


def views(x):
    """Take one page at +7, one at +7−age and one at +1 in that order."""
    which = np.array([(6, 6-age, 0) for age in AGES])
    return x[np.arange(7)[:, None, None], np.arange(STARTS)[None, :, None], which[:, None, :]]


def targets(test):
    """Validate the task clock and the ring before using any target for scoring."""
    data = exam(test)
    history, future = data["history"], data["future"]
    for x, frames in ((history, 24), (future, 8)):
        if x.shape != (7, STARTS, frames, 16) or x.dtype != np.uint8:
            raise ValueError("Unexpected shape or dtype for the rotating pages")
    last = history[:, :, -1]
    if not (np.sort(last, axis=-1) == np.arange(16)).all():
        raise ValueError("Expected 16 distinct letter IDs on each page")
    direction = {"right": 1, "left": -1}[test]
    for age in AGES:
        for t in range(-23, 9):
            actual = history[age, :, 23+t] if t <= 0 else future[age, :, t-1]
            rotated = np.roll(last[age], direction*((age+t)//7), axis=-1)
            if not np.array_equal(actual, rotated):
                raise ValueError(f"Incorrect {test} shift at age {age}, offset {t}")
    controls = dict(copy=last, correct=np.roll(last, direction, axis=-1),
                    opposite=np.roll(last, -direction, axis=-1))
    return GLYPHS[views(future)], {key: GLYPHS[value] for key, value in controls.items()}


def predictions(path, mode):
    """External answers compete with every printed glyph and blank, even for Symbols."""
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != ({"pixels", "direct"} if mode == "Symbols" else {"pixels"}):
            raise ValueError(f"Unexpected archive fields for {mode} in {path}")
        images = f["pixels"]
        if images.shape != (7, STARTS, 8, 64, 64) or images.dtype != np.uint8:
            raise ValueError(f"Invalid pixels in {path}")
        sampled = views(images).reshape(-1, len(VIEWS), 64, 64)
        cells = np.broadcast_to(np.arange(16), (*sampled.shape[:2], 16))
        ids, clear = F.decode(sampled, cells)
        shape = (7, STARTS, len(VIEWS), 16)
        result = dict(external=(ids.reshape(shape), clear.reshape(shape)))
        if mode == "Symbols":
            direct = f["direct"]
            if (direct.shape != (7, STARTS, 8, 16) or direct.dtype != np.int64
                    or (direct < 0).any() or (direct >= len(LETTERS)).any()):
                raise ValueError(f"Invalid direct answers in {path}")
            result["direct"] = GLYPHS[views(direct)], None
    return result


def counts(truth, ids, clear, previous, opposite):
    """Cell totals, complete pages and matches to the old or opposite-rule glyph."""
    hit = truth == ids
    frames = hit.all(-1)
    result = dict(total=truth.size, correct=int(hit.sum()), frame_total=frames.size,
                  frame_correct=int(frames.sum()), previous=int((ids == previous).sum()),
                  opposite=int((ids == opposite).sum()))
    if clear is not None:
        legible = clear.all(-1)
        result.update(clear=int(clear.sum()), clear_correct=int((hit & clear).sum()),
                      blank=int((ids == F.BLANK).sum()), frame_clear=int(legible.sum()),
                      frame_clear_correct=int((frames & legible).sum()))
    return result


def paired(before, after):
    """Match individual cells by shuffle, age and position."""
    return dict(both=int((before & after).sum()), gained=int((~before & after).sum()),
                lost=int((before & ~after).sum()), neither=int((~before & ~after).sum()))


def summarize(truth, controls, answers, initial=None):
    def group(index):
        result = {}
        for j, view in enumerate(VIEWS):
            result[view] = {}
            for name, (ids, clear) in answers.items():
                visible = clear[index, :, j] if clear is not None else None
                result[view][name] = counts(truth[index, :, j], ids[index, :, j], visible,
                                            controls["copy"][index], controls["opposite"][index])
        if initial is not None:
            result["paired"] = {}
            future = truth[index, :, 0]
            for name, (ids, _) in answers.items():
                before = initial[name][0][index, :, 0] == future
                result["paired"][name] = paired(before, ids[index, :, 0] == future)
        return result

    return dict(**group(slice(None)), ages={str(p): group(p) for p in AGES})


def score(folder, mode, test, saves):
    truth, controls = targets(test)
    result = {}
    for name, page in controls.items():
        ids = np.broadcast_to(page[:, :, None, :], truth.shape)
        result[name] = summarize(truth, controls, dict(external=(ids, np.ones_like(ids, bool))))
    result["optical"] = summarize(truth, controls, predictions(folder / f"{test}_optical.npz", mode))
    # A continuation can inherit learned weights. Read its actual zero forecast for each test.
    for tick in saves:
        key = f"forecast_{tick}"
        answers = predictions(folder / f"{test}_{key}.npz", mode)
        if tick == 0:
            initial = answers
        result[key] = summarize(truth, controls, answers, initial)
        print(test, tick, "+7", result[key]["plus7"], flush=True)
    return result


def tables(out):
    folder = out / "Run"
    info = json.loads((folder / "info.json").read_text())
    mode, saves, tests = (info[k] for k in ("mode", "saves", "tests"))
    if mode not in ("Pixels", "Symbols") or tests not in (["right"], ["right", "left"]):
        raise ValueError("Unregistered display mode or direction tests")
    if (not saves or any(type(t) is not int for t in saves)
            or saves[0] != 0 or saves != sorted(set(saves))):
        raise ValueError("Expected increasing checkpoints starting at zero")
    results = {test: score(folder, mode, test, saves) for test in tests}
    report = dict(mode=mode, tests=tests, saves=saves, letters=LETTERS, uniform_rate=1/len(LETTERS), results=results)
    F.archive(out / "summary.json", report, False)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    tables(**vars(parser.parse_args()))
