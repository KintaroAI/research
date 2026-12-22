"""Task 00285. Score pre-update predictions and select frames for the live timeline."""
import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from folio_eval import archive
from priming_audit import load, require
from priming_scores import _read
import stream_data as D


ARMS = ("Learned", "Retrieved")
RULES = ("R", "N", "S")
SLOTS = (-1, 0, 3)


def hits(truth, predicted):
    """The same position must be correct in both adjacent cue orders."""
    require(len(truth) % 2 == 0 and truth.shape == predicted.shape == (len(truth), 16),
            "Expected paired answers")
    require(np.all(truth[::2] != truth[1::2]), "Orders must have different answers")
    return (truth == predicted).reshape(-1, 2, 16).all(1)


def rates(pairs):
    count, n = int(pairs.sum()), pairs.size
    return dict(hits=count, n=n, pct=100*count/n)


def first_95(pairs):
    """Return windows through the end of the first passing, complete 16-pair block."""
    n = len(pairs)//16
    blocks = pairs[:n*16].reshape(n, 16, 16)
    passed = np.flatnonzero(100*blocks.sum((1, 2)) >= 95*256)
    return 32*(int(passed[0])+1) if len(passed) else None


def slots(values):
    return {str(slot): int(np.count_nonzero(values == slot)) for slot in SLOTS}


def summarize(visits, route, event, truth, predictions):
    """Use zero-based half-open visit ranges and one-based elapsed window counts."""
    rows, events, kinds = [], [], {}
    starts, exposure, parts = {}, {}, {}
    for number, visit in enumerate(visits, 1):
        key, a, b = visit["kind"], visit["start"], visit["stop"]
        require(a == (rows[-1]["stop"] if rows else 0) and b > a, "Visit order")
        prior = exposure.get(key, 0)
        starts.setdefault(key, []).append(a)
        exposure[key] = prior+b-a
        triggers = [dict(window=i+1, exposure=prior+i-a+1, kind=key, slot=int(event[i]))
                    for i in (np.flatnonzero(event[a:b] >= 0)+a).tolist()]
        events.extend(triggers)
        current = dict(**visit, visit=number, prior=prior, returning=prior > 0,
                       first_route=int(route[a]), slots=slots(route[a:b]), events=triggers, arms={})
        if key in RULES:
            require(b-a >= 32, "Visit is shorter than the first 16 pairs")
            for arm in ARMS:
                ok = hits(truth[a:b], predictions[arm][a:b])
                parts.setdefault((key, arm), []).append(ok)
                current["arms"][arm] = dict(first_pair=rates(ok[:1]), first_16=rates(ok[:16]),
                                            full=rates(ok), first_95=first_95(ok))
        rows.append(current)
    require(rows[-1]["stop"] == len(route) == len(event), "Incomplete visits")
    for key, indices in starts.items():
        slot_counts = np.concatenate([route[v["start"]:v["stop"]] for v in visits if v["kind"] == key])
        entry = dict(windows=exposure[key], slots=slots(slot_counts), first_routes=slots(route[indices]),
                     returns=slots(route[indices[1:]]), arms={})
        if key in RULES:
            for arm in ARMS:
                ok = np.concatenate(parts[key, arm])
                require(len(ok) >= 250, "Incomplete first 500 windows")
                entry["arms"][arm] = dict(first_500=rates(ok[:250]), full=rates(ok),
                                          first_95=first_95(ok))
        kinds[key] = entry
    return dict(visits=rows, events=events, kinds=kinds)


def indices(visits, route, event):
    chosen = set(range(0, len(route), 125))
    for visit in visits:
        a, b = visit["start"], visit["stop"]
        chosen.update(range(a, min(b, a+4)))
        chosen.add(b-1)
    chosen.update((np.flatnonzero(route[1:] != route[:-1])+1).tolist())
    for i in np.flatnonzero(event >= 0):
        chosen.update(range(max(0, i-3), min(len(route), i+3)))
    return np.array(sorted(chosen), dtype=np.int64)


def save(path, arrays):
    if path.exists():
        with np.load(path, allow_pickle=False) as old:
            require(set(arrays) == set(old), f"Different fields in {path}")
            for key, value in arrays.items():
                np.testing.assert_array_equal(old[key], value, strict=True)
        return
    with NamedTemporaryFile(dir=path.parent, prefix=path.name+".") as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.link(f.name, path)


def tables(out, cache):
    folder = out/"Run"
    visits = D.schedule()
    n = sum(D.COUNTS.values())
    actual = np.empty(n, dtype=np.uint8)
    for visit in visits:
        actual[visit["start"]:visit["stop"]] = D.KINDS.index(visit["kind"])
    controller = load(folder, "controller")
    route, event = (controller[k].numpy() for k in ("route", "event"))
    for choices in (route, event):
        require(choices.shape == (n,) and choices.dtype == np.int8 and np.isin(choices, SLOTS).all(),
                "Unexpected controller trace")
    require((route[event >= 0] == -1).all(), "Recruitment influenced its triggering prediction")
    target = load(cache, "stream")["pixels"][:, 6].numpy()
    live = {arm: load(folder/arm, "live").numpy() for arm in ARMS}
    default = load(cache, "default")["prediction"].numpy()
    relevant = np.flatnonzero(np.isin(actual, [D.KINDS.index(k) for k in RULES]))

    def read(images):
        require(images.shape == (n, 64, 64) and images.dtype == np.uint8, "Invalid live images")
        labels = np.zeros((n, 16), np.uint8)
        for i in range(0, len(relevant), 1024):
            ix = relevant[i:i+1024]
            labels[ix] = _read(images[ix])
        return labels

    truth = read(target)
    predictions = {}
    for arm, images in live.items():
        require(np.array_equal(images[route == -1], default[route == -1]),
                f"{arm} altered an unmatched forecast")
        predictions[arm] = read(images)
        print("Decoded", arm, len(relevant), "live rule windows", flush=True)
    result = summarize(visits, route, event, truth, predictions)
    index = indices(visits, route, event)
    views = load(cache, "views")
    save(out/"timeline.npz", dict(actual=actual, route=route, event=event))
    save(out/"previews.npz", dict(index=index, opening=views["opening"].numpy()[index],
                                 last=views["last"].numpy()[index], target=target[index],
                                 prediction=np.stack([live[k][index] for k in ARMS])))
    archive(out/"visits.json", result, False)
    for key in RULES:
        print(key, result["kinds"][key], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "cache"):
        parser.add_argument("--"+key, type=Path, required=True)
    tables(**vars(parser.parse_args()))
