"""Read-only CPU audit for direction schedules on rotating pages.

The schedule and save times come from the caller independently of the run.
Rebuild the training stream, verify optimizer snapshots and replay sampled
losses and forecasts. Recount the open scores and paired +7 decisions from
the pixels under the two histories of each current grid.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

import shift_check as C
from folio_check import require


TESTS = ("right", "left")


def schedule(directions, saves, interleave=False):
    require(set(directions) == {"R", "L"}, "Expected a schedule of R and L episodes")
    require(len(saves) >= 3 and saves[0] == 0 and saves[-1] == 500*len(directions)
            and all(a < b and b % 500 == 0 for a, b in zip(saves, saves[1:])),
            "Expected increasing saves from zero through the last episode")
    if interleave:
        require(directions == "RL"*(len(directions)//2) and all(t % 1000 == 0 for t in saves),
                "Interleaving requires complete RL pairs and saves after both episodes")


def training(folder, directions, saves, interleave=False):
    """Rebuild the stream without using the trainer's episode generator."""
    schedule(directions, saves, interleave)
    with np.load(folder / "training.npz", allow_pickle=False) as archive:
        starts, losses, hashes = (archive[key] for key in ("starts", "losses", "sha256"))
    n = len(directions)
    if interleave:
        # Decode each optimizer step as a pair number, a window offset and a stream.
        pair, step = np.divmod(np.arange(n*469), 938)
        expected = 1000*pair + 500*(step % 2) + step//2
    else:
        expected = (500*np.arange(n)[:, None]+np.arange(469)).ravel()
    np.testing.assert_array_equal(starts, expected, strict=True)
    require(losses.shape == (n*469, 2) and losses.dtype == np.float32
            and np.isfinite(losses).all() and (losses >= 0).all(), "Invalid loss trace")
    require(hashes.shape == (n, 32) and hashes.dtype == np.uint8, "Invalid episode digests")
    stream = hashlib.sha256()
    prefixes, probes, boards = {}, {}, []
    for i, direction in enumerate(directions):
        frames = C.episode(i, 1 if direction == "R" else -1)
        require(hashlib.sha256(frames).digest() == hashes[i].tobytes(), f"Changed episode {i}")
        boards.append(frames[0].copy())
        tick = 500*i
        if tick in saves:
            # Hashes stay in episode order. The next update after a pair starts on the right.
            prefixes[tick] = stream.hexdigest()
            probes[tick] = frames[:32].copy(), losses[i*469]
        stream.update(frames)
    prefixes[n*500] = stream.hexdigest()
    C.distinct(boards+list(C.grids()))
    return prefixes, probes


def memory_checkpoint(folder, tick, weights, previous):
    """Inspect S and recover the implicit F from the actual live predictor W."""
    def cpu_storage(storage, location):
        require(location == "cpu", f"Expected CPU slow weights at {tick}")
        return storage

    path = folder / f"slow_{tick}.pt"
    slow = torch.load(path, map_location=cpu_storage, weights_only=True, mmap=True)
    require(isinstance(slow, torch.Tensor) and slow.dtype == torch.float64
            and slow.layout == torch.strided and slow.shape == weights.shape == (C.F.PARAMETERS,)
            and slow.device.type == "cpu", f"Invalid slow weights at {tick}")
    fast = weights.double() - slow
    norms = tuple(torch.linalg.vector_norm(x).item() for x in (slow, fast))
    require(all(math.isfinite(x) for x in norms), f"Non-finite slow or fast norm at {tick}")
    if tick == 0:
        require(torch.equal(slow, weights.double()), "Slow weights must start at the live predictor")
    else:
        require(norms[1] > 0 and not torch.equal(slow, previous),
                f"Slow weights did not move or fast component vanished at {tick}")
    print("Memory", tick, "slow_l2", norms[0], "fast_l2", norms[1], flush=True)
    return slow


def run(folder, model, directions, saves, interleave=False, memory=False):
    info = json.loads((folder / "info.json").read_text())
    require(isinstance(info.get("name"), str) and info["name"].strip(), "Missing run name")
    require(info.get("interleave", False) is interleave, "Wrong training metadata for interleave")
    require(info.get("memory") == {"slow": 3000, "decay": 1000} if memory else "memory" not in info,
            "Wrong training metadata for memory")
    expected_slow = {f"slow_{tick}.pt" for tick in saves} if memory else set()
    require({p.name for p in folder.glob("slow_*.pt")} == expected_slow, "Wrong set of slow checkpoints")
    expected = dict(mode="Pixels", seed=1, base_sha256=C.F.SHA256, initial_sha256=C.F.INITIAL,
                    directions=directions, saves=list(saves), tests=list(TESTS), prior_updates=0,
                    lr=3.e-5, model=model.cfg)
    for key, value in expected.items():
        require(info.get(key) == value, f"Wrong training metadata for {key}")
    prefixes, probes = training(folder, directions, saves, interleave)
    previous = None
    slow = None
    for tick in saves:
        weights, previous = C.checkpoint(folder, "Pixels", tick, 0, prefixes[tick], previous)
        if memory:
            slow = memory_checkpoint(folder, tick, weights, slow)
        if tick in probes:
            torch.nn.utils.vector_to_parameters(weights, model.predictor.parameters())
            C.loss_probe(model, "Pixels", *probes[tick])
    print(info["name"], "verified", len(directions), "episodes and", 469*len(directions),
          "updates through", saves[-1], "ticks", flush=True)


def read_test(folder, model, direction, saves, rows):
    """Use the independent reader for every output. Keep the actual +7 answers for pairing."""
    past, future, current, correct, opposite = C.exam(direction)
    targets, last, reverse = C.IDS[future], C.IDS[current], C.IDS[opposite]
    controls = dict(copy=last, correct=C.IDS[correct], opposite=reverse)
    require(set(rows) == {*controls, "optical", *(f"forecast_{s}" for s in saves)},
            f"Wrong set of {direction} forecasts")
    for name, page in controls.items():
        guess = np.broadcast_to(page[None, :, None], targets.shape)
        answers = dict(external=(guess, np.ones_like(guess, bool)))
        require(C.summary(targets, last, reverse, answers) == rows[name], f"Wrong {direction} {name}")

    initial, outputs = None, {}
    for tick in (None, *saves):
        name = "optical" if tick is None else f"forecast_{tick}"
        if tick is not None:
            state = C.F.load(folder / f"{tick}.pt")
            torch.nn.utils.vector_to_parameters(state["weights"], model.predictor.parameters())
        path = folder / f"{direction}_{name}.npz"
        answers = C.archive(path, "Pixels", model, future if tick is None else past, tick is None)
        if tick is not None:
            ids, clear = answers["external"]
            outputs[tick] = ids[:, :, 6].copy(), clear[:, :, 6].copy()
            if tick == 0:
                initial = dict(external=outputs[0][0])
        require(C.summary(targets, last, reverse, answers, initial) == rows[name],
                f"Wrong {direction} counts for {name}")
    return outputs


def matched(a, b, right, left):
    """Partition paired cells by correctness, then test the two constant answers."""
    x, clear_x = a
    y, clear_y = b
    r, l = x == right, y == left
    both = r & l
    clear = both & clear_x & clear_y
    split = C.delta(r, l)
    return dict(total=r.size, right=int(r.sum()), left=int(l.sum()), both=split["both"],
                both_clear=int(clear.sum()), right_only=split["lost"], left_only=split["gained"],
                neither=split["neither"], common_right=int(((x == right) & (y == right)).sum()),
                common_left=int(((x == left) & (y == left)).sum()), frame_total=r.size//16,
                both_frames=int(both.all(-1).sum()), both_clear_frames=int(clear.all(-1).sum()))


def thresholds(row, acquired):
    """Integer tests include equality, evaluated separately at each checkpoint."""
    n = row["total"]
    reliable = all(acquired.values()) and 4*row["both"] >= n
    strong = 10*min(row["right"], row["left"]) >= 7*n and 5*row["both"] >= 3*n
    return dict(acquired=acquired, reliable=reliable, strong=strong)


def decision(rows, saves):
    last = list(saves[-2:])
    checks = [rows[str(t)] for t in last]
    n = checks[0]["total"]
    # Chronological order and then right before left break exact ties.
    worst, tick, direction = min(((rows[str(t)][d], t, d) for t in last for d in TESTS),
                                 key=lambda item: item[0])
    return dict(last=last, reliable=all(r["reliable"] for r in checks),
                strong=all(r["strong"] for r in checks), worst_pct=100*worst/n,
                worst_tick=tick, worst_direction=direction,
                worst_joint_pct=100*min(r["both"] for r in checks)/n)


def pairs(outputs, scores, saves):
    right, left = (C.IDS[C.exam(direction)[3]] for direction in TESTS)
    rows = {}
    for tick in saves:
        a, b = (outputs[d][tick] for d in TESTS)
        ages = {str(i): matched((a[0][i], a[1][i]), (b[0][i], b[1][i]), right, left)
                for i in C.AGES}
        row = {k: sum(age[k] for age in ages.values()) for k in ages["0"]}
        # Apply the original shift test to this save against its own direction's initialization.
        acquired = {}
        for d in TESTS:
            result = scores[d]
            acquired[d] = C.acquired(dict(copy=result["copy"], forecast_0=result["forecast_0"],
                                          forecast_48000=result[f"forecast_{tick}"]))
        rows[str(tick)] = dict(**row, ages=ages, **thresholds(row, acquired))
    return dict(saves=list(saves), horizon=7, results=rows, decision=decision(rows, saves))


def check(out, vision, directions, saves, interleave=False, memory=False):
    schedule(directions, saves, interleave)
    folder = out / "Run"
    model = C.F.initial(vision)
    run(folder, model, directions, saves, interleave, memory)
    summary = json.loads((out / "summary.json").read_text())
    scores = summary.pop("results")
    require(summary == dict(mode="Pixels", tests=list(TESTS), saves=list(saves), letters=C.LETTERS,
                            uniform_rate=1/16) and set(scores) == set(TESTS), "Wrong summary metadata")
    outputs = {d: read_test(folder, model, d, saves, scores[d]) for d in TESTS}
    expected = pairs(outputs, scores, saves)
    recorded = json.loads((out / "pairs.json").read_text())
    require(recorded.get("decision") == expected["decision"], "Wrong final pair decision")
    for tick, row in expected["results"].items():
        require(recorded["results"].get(tick) == row, f"Wrong paired comparison at {tick}")
    require(recorded == expected, "Wrong paired comparison metadata")
    print("Verified both histories, all open scores, controls and paired decisions.",
          expected["decision"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--directions", required=True)
    parser.add_argument("--interleave", action="store_true",
                        help="Check right then left updates at each offset of each pair")
    parser.add_argument("--memory", action="store_true",
                        help="Check slow weights and report the implicit fast component at each save")
    parser.add_argument("--saves", type=lambda s: tuple(map(int, s.split(","))), required=True)
    torch.set_num_threads(2)
    check(**vars(parser.parse_args()))
