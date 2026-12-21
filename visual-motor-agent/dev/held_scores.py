"""Task 00240. CPU-only readings of seven page ages against the vm-00224 Page run.

Ages 0..6 are the last observed page's age. Every +7 and every onset
targets the same new page. At +1 only the last age sees a new page.
The pooled counts include seven correlated readings of each target.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import folio_data as D
import folio_eval as F
from held_data import ARM, HOLD, exam


AGES = tuple(range(HOLD))
PARTS = {"page": 16, "first_8": 8}


def counts(truth, ids, clear):
    """Use vm-00224 denominators. Blank participates in the mode, ties favor lower IDs."""
    if truth.shape != ids.shape or clear.shape != truth.shape or clear.dtype != bool:
        raise ValueError("Mismatched glyph readings")
    row = F.counts(truth, ids, clear, whole=truth.shape[-1] == 16)
    histogram = np.bincount(ids.ravel(), minlength=F.BLANK+1)
    return dict(**row, mode_id=int(histogram.argmax()), mode_count=int(histogram.max()))


def paired(truth, previous, now):
    """Count the same targets at each age, repeating the prior run's hit mask."""
    old = truth == previous
    new = truth == now
    return dict(both=int((old & new).sum()), new_only=int((~old & new).sum()),
                old_only=int((old & ~new).sum()), neither=int((~old & ~new).sum()))


def compare(truth, last, old, held):
    """Summarize new characters separately from persistent +1 pages."""
    result = {}
    for name, width in PARTS.items():
        target = truth[:, :width]
        previous = tuple(a[:, :width] for a in old)
        new = np.broadcast_to(target, (HOLD, *target.shape))
        early = np.broadcast_to(last[:, :width], new.shape).copy()
        early[-1] = target

        def readings(index):
            row = {}
            for key, y in (("plus7", new), ("onset", new), ("plus1", early)):
                answer, clear = held[key]
                row[key] = counts(y[index], answer[index, :, :width], clear[index, :, :width])
            row["paired"] = paired(new[index], previous[0], held["plus7"][0][index, :, :width])
            return row

        result[name] = dict(previous=counts(target, *previous), **readings(slice(None)),
                            ages={str(age): readings(age) for age in AGES})
    return result


def decode(images):
    """Read all 16 cells in each supplied frame with the registered reader."""
    cells = np.broadcast_to(np.arange(16), (*images.shape[:-2], 16))
    return F.decode(images, cells)


def load(path, shape):
    frames = np.load(path, mmap_mode="r", allow_pickle=False)
    if frames.shape != shape or frames.dtype != np.uint8:
        raise ValueError(f"Wrong video shape or dtype in {path}")
    return frames


def forecasts(out, previous, source, n):
    raw = load(previous / "Page" / (source+".npy"), (n, 32, 64, 64))
    old = tuple(a[:, 0] for a in decode(raw[:, :1]))
    video = load(out / ARM / (source+".npy"), (HOLD, n, 8, 64, 64))
    held = {}
    # A phase at either end reuses one of the fixed offsets for onset.
    for key, offsets in (("plus7", [6]*HOLD), ("plus1", [0]*HOLD), ("onset", range(6, -1, -1))):
        gathered = np.stack([video[p, :, j] for p, j in enumerate(offsets)], axis=1)
        held[key] = tuple(a.transpose(1, 0, 2) for a in decode(gathered))
    return old, held


def inputs(previous, corpus):
    """Check paired continuations, the final observed page and all target times."""
    ref = D.exam("Page", corpus)
    hashes = json.loads((previous / "Page" / "exam.json").read_text())
    for key in ("history", "future"):
        if hashes[key+"_sha256"] != hashlib.sha256(np.ascontiguousarray(ref[key])).hexdigest():
            raise ValueError(f"Changed vm-00224 {key}")
    pages = np.concatenate((ref["history"][:, -5:], ref["future"][:, :2]), axis=1)
    truth = ref["truth"][:, 0].copy()
    common = {k: ref[k] for k in ("last", "recordings", "starts")}
    del ref
    data = exam(corpus)
    for k, expected in dict(common, truth=truth).items():
        np.testing.assert_array_equal(data[k], expected, strict=True, err_msg=f"Unpaired {k}")
    for key, times in (("history", range(-23, 1)), ("future", range(1, 9))):
        x = data[key]
        if x.shape != (HOLD, len(truth), len(times), 64, 64) or x.dtype != np.uint8:
            raise ValueError(f"Wrong Hold7 {key} shape")
        for p in AGES:
            for j, t in enumerate(times):
                if not np.array_equal(x[p, :, j], pages[:, 4+(p+t)//HOLD]):
                    raise ValueError(f"Wrong held {key} at age {p}, tick {t}")
    # Copy the complete observed page. The symbolic controls use only its last character.
    cells = np.broadcast_to(np.arange(16), (len(truth), 1, 16))
    baseline = dict(history=pages[:, 4:5], cells=cells, last=common["last"])
    return truth, baseline


def check_reference(previous, name, row):
    """The freshly decoded +1 and first eight must reproduce the archived reading."""
    reference = previous[name]
    for part, expected in (("page", reference["frames"]["1"]), ("first_8", reference["characters"]["first_8"])):
        original = row[part]
        if {k: v for k, v in original.items() if k not in ("mode_id", "mode_count")} != expected:
            raise ValueError(f"Changed vm-00224 {name} {part}")


def tables(out, previous, corpus, optical_only=False):
    saves = [] if optical_only else list(D.SAVES)
    report = dict(saves=saves, ages=list(AGES), controls={}, sources={})
    reference = json.loads((previous / "summary.json").read_text())["arms"]["Page"]
    truth, context = inputs(previous, corpus)
    for key, ids, clear in F.baselines(F.characters("train", corpus), context):
        if key == "copy":
            copy = (ids[:, 0], clear[:, 0])
            if not copy[1].all() or not np.array_equal(copy[0][:, -1], context["last"]):
                raise ValueError("Unrecognized observed page")
        else:
            row = {part: counts(truth[:, :w], ids[:, 0, :w], clear[:, 0, :w]) for part, w in PARTS.items()}
            check_reference(reference, key, row)
            report["controls"][key] = row
    for key in ("copy", "optical", *(f"forecast_{t}" for t in saves)):
        if key == "copy":
            old = copy
            repeated = tuple(np.broadcast_to(x, (HOLD, *x.shape)) for x in copy)
            held = dict.fromkeys(("plus7", "onset", "plus1"), repeated)
        else:
            old, held = forecasts(out, previous, key, len(truth))
        row = compare(truth, copy[0], old, held)
        check_reference(reference, key, {part: r["previous"] for part, r in row.items()})
        report["sources"][key] = row
        print(key, "Page +1", row["page"]["previous"], "Hold7 +7", row["page"]["plus7"], flush=True)
    F.archive(out / ("optical.json" if optical_only else "summary.json"), report, False)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "previous", "corpus"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--optical-only", action="store_true")
    tables(**vars(parser.parse_args()))
