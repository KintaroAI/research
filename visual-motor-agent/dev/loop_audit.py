"""Read-only CPU audit of task 00281. No cache, GPU or forecast generator required."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import loop_data
from loop_model import Adam, Loop
from priming_audit import load, read, recount, require
from priming_tables import ORIGINAL
from world.printed_world import ALPHABET


MODELS = ("Delay", "Memory", "Budget", "Fatigue")
TIMES = (0, 500, 3000, 6000, 12000, 24000)
GAPS = (3, 4, 6, 8, 12, 16)
EXTRA = ("Memory_short", "Memory_swap", "Fatigue_off")
VIEWS = dict(A=(896, 2), D=(896, 2), O=(512,), Discs=(1024,), R=(1536,), N=(1536,))


def trace_check(trace, name, steps, batch):
    require(trace.dtype == torch.float32 and trace.shape == (steps, 14)
            and torch.isfinite(trace).all() and (trace >= 0).all(), f"{name} trace")
    mean, mask, top = trace[:, 2:6], trace[:, 6:10], trace[:, 10:]
    require((mean.sum(1)-1).abs().max() < 1e-5, f"{name} mixture")
    require(torch.equal(mask, (mean > 0).float()), f"{name} support")
    require((top.sum(1) == 1).all() and torch.equal(top*batch, (top*batch).round())
            and (top <= mask).all(), f"{name} top choices")
    # Top two are chosen for each example. The recorded mask is the union
    # across the batch and can therefore contain more than two branches.
    sparse = name in ("Budget", "Fatigue")
    require((mask.sum(1) >= (2 if sparse else 4)).all(), f"{name} active branches")
    return mask


def compare(before, after, masks, adapting):
    """Check exact forks and idle slots, including both Adam moments and clocks."""
    require(set(before["model"]) == set(after["model"]) and
            set(before["adam"]) == set(after["adam"]), "Unexpected checkpoint fields")
    for name in set(before["model"])-set(before["adam"]):
        require(torch.equal(before["model"][name], after["model"][name]), f"{name} buffer")
    for name in before["adam"]:
        if name in ("up", "bias", "down"):
            inc = masks.sum(0)
        else:
            frozen = name in ("head", "offset") and not adapting
            inc = torch.tensor([0 if frozen else len(masks)])
        old = [before["model"][name], *before["adam"][name]]
        new = [after["model"][name], *after["adam"][name]]
        require(torch.equal(old[-1].flatten()+inc, new[-1].flatten()), f"{name} clock")
        require((new[2] >= 0).all(), f"{name} Adam variance")
        idle = inc == 0
        for a, b in zip(old, new, strict=True):
            require(a.shape == b.shape and a.dtype == b.dtype and torch.isfinite(b).all(),
                    f"{name} invalid state")
            if idle.any():
                require(torch.equal(a.reshape(len(inc), -1)[idle], b.reshape(len(inc), -1)[idle]),
                        f"{name} idle state changed")


def training(folder):
    for stage, seed, rows, batch in (("calibrate", 281, 42000, 8), ("continue", 282, 24000, 4)):
        adapting = stage == "continue"
        order = torch.randperm(rows, generator=torch.Generator().manual_seed(seed))
        sha = hashlib.sha256(order.numpy()).hexdigest()
        info = json.loads((folder/f"{stage}.json").read_text())
        require((info["stage"], info["rows"], info["batch"], info["order"]) ==
                (stage, rows, batch, sha), f"{stage} schedule")
        for name in MODELS[1:] if adapting else MODELS:
            trace = load(folder, f"{name}_{stage}_trace")
            masks = trace_check(trace, name, rows//batch, batch)
            if adapting:
                prev = load(folder, name)
            else:
                model = Loop(name, "cpu")
                prev = dict(model=model.state_dict(), adam=Adam(model).state)
            i = 0
            for tick in TIMES if adapting else (rows,):
                label = f"{name}_{tick}" if adapting else name
                saved = load(folder, label)
                require((saved["name"], saved["rows"], saved["batch"], saved["order"]) ==
                        (label, tick, batch, sha), f"{label} schedule")
                j = tick//batch
                compare(prev, saved, masks[i:j], adapting)
                i, prev = j, saved
            print(stage, name, len(trace), "steps, branch updates",
                  masks.sum(0).int().tolist(), flush=True)


def relation(history, answers, marker):
    """Recover the direction independently from the rendered a–d ring."""
    cue, later = read(history[:, 4]).astype(int), read(history[:, 8]).astype(int)
    delta = (later-cue) % 4
    require(np.all((delta == 1) | (delta == 3)), "Invalid cue step")
    positive = (delta == 1) ^ (marker == "N")
    expected = np.where(positive, ALPHABET.index("m"), ALPHABET.index("n"))
    np.testing.assert_array_equal(answers, expected)
    require(np.array_equal(cue[::2], later[1::2]) and np.array_equal(cue[1::2], later[::2])
            and np.array_equal(history[::2, 12:], history[1::2, 12:]), "Order inputs differ")


def inputs(out):
    """Rebuild every source hash and score key with no training or test cache."""
    loop_data.disjoint()
    records, labels, remainder = {}, {}, {}
    for key, n in dict(A=12000, D=12000, O=6000, R=12000, N=24000).items():
        digest = hashlib.sha256()
        seen = 0
        for raw in loop_data.train(key):
            digest.update(raw)
            seen += len(raw)
        require(seen == n, f"{key} training count")
        records["train_"+key] = dict(n=n, sha256=digest.hexdigest())
    print("Regenerated training streams", flush=True)
    for key, shape in VIEWS.items():
        digest, tail = hashlib.sha256(), hashlib.sha256()
        seen, rows = 0, []
        for history, target in loop_data.test(key):
            digest.update(history)
            if key != "Discs":
                rows.append(read(target[:, 6]))
            if key in ("R", "N"):
                require(history.shape[1] == 4*(3+GAPS[seen//256]), "Delay order")
                relation(history, rows[-1], key)
                tail.update(history[:, 4:].tobytes())
            seen += len(history)
        require(seen == shape[0], f"{key} test count")
        records["test_"+key] = dict(n=seen, sha256=digest.hexdigest())
        if rows:
            labels[key] = np.concatenate(rows)
        if key in ("R", "N"):
            remainder[key] = tail.hexdigest()
    require(remainder["R"] == remainder["N"], "Unmatched marker tests")
    require(records == json.loads((out/"manifest.json").read_text()), "Changed data manifest")
    print("All open inputs, hashes and order targets matched", flush=True)
    return labels


def paired(r, n, labels):
    """Independently count exact pairs of orders and intersections by gap."""
    hits = {}
    for key, pages in (("R", r), ("N", n)):
        ok = read(pages) == labels[key]
        hits[key] = ok.reshape(6, 128, 2, 16).all(axis=2)
    hits["both"] = np.logical_and(hits["R"], hits["N"])

    def rates(index):
        row = {"counts": {}}
        for k, values in hits.items():
            x = values[index]
            count = int(x.sum())
            row[k] = 100*count/x.size
            row["counts"][k] = dict(hits=count, n=x.size)
        return row

    return rates(slice(None)), {str(g): rates(i) for i, g in enumerate(GAPS)}


def identities(name, pages, folder):
    """Once cues leave the visible 24 frames, even and odd rows are identical."""
    if name in ("Original", "Delay", "Memory_short"):
        for k in ("R", "N"):
            require(np.array_equal(pages[k][512::2], pages[k][513::2]), f"{name} {k} hidden cues")
        # The initial marker drops out two clips before the second order cue.
        require(np.array_equal(pages["R"][256:], pages["N"][256:]), f"{name} hidden marker")
    if name.endswith(("_0", "_0_restored", "_short", "_swap")):
        reference = name.split("_")[0]
        keys = ("A", "D", "O", "Discs") if name in ("Memory_short", "Memory_swap") else VIEWS
        with np.load(folder/f"{reference}.npz", allow_pickle=False) as initial:
            for k in keys:
                require(np.array_equal(pages[k], initial[k]), f"{name} {k} differs from {reference}")


def forecasts(out, labels):
    summary = json.loads((out/"summary.json").read_text())
    folder = out/"pages"
    names = ["Original", *MODELS, *EXTRA]
    names.extend(f"{m}_{t}{suffix}" for m in MODELS[1:] for t in TIMES
                 for suffix in ("", "_restored"))
    require(set(names) == set(summary) == {p.stem for p in folder.glob("*.npz")},
            "Incomplete comparison set")
    previous = [labels[k] for k in ("A", "D", "O")]

    def check(name):
        with np.load(folder/f"{name}.npz", allow_pickle=False) as saved:
            pages = dict(saved)
        require(set(pages) == set(VIEWS), f"Unexpected fields in {name}")
        for key, shape in VIEWS.items():
            x = pages[key]
            require(x.dtype == np.uint8 and x.shape == (*shape,64,64), f"{name} {key} images")
        identities(name, pages, folder)
        extra, gaps = paired(pages["R"], pages["N"], labels)
        row = recount(pages, previous)
        row["counts"].update(extra.pop("counts"))
        row.update(extra, gaps=gaps)
        require(row == summary[name], f"{name} scores differ")
        if name == "Original":
            for k, (h, n) in ORIGINAL.items():
                require(row["counts"][k] == dict(hits=h, n=n), f"Changed baseline {k}")

    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, _ in enumerate(pool.map(check, names), 1):
            if i % 8 == 0 or i == len(names):
                print("Verified forecast archives", i, "/", len(names), flush=True)


def audit(out):
    training(out/"Run")
    forecasts(out, inputs(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    audit(parser.parse_args().out)
