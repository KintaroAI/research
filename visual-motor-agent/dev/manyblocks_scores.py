"""Task 00454. Read every tile and command on matched boards with 0 to 10 obstacles."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import boardvision_scores as vision
from cursor_check import array, require
from folio_eval import archive
from visionloop_objects import classify, LABELS
import visionloop_scores as loop


def validate_layouts(starts, counts, actions):
    n = len(counts)
    array(starts, (n, 12), np.int16, "layouts")
    array(counts, (n,), np.uint8, "counts")
    array(actions, (n,), "S1", "commands")
    used = np.arange(12) < 2+counts[:, None]
    require(counts.max() <= 10 and np.all((starts[used] >= 0) & (starts[used] < 36))
            and np.all(starts[~used] == -1), "Bad layout or padding")
    locations = starts[..., None] == np.arange(36)
    require(np.all(locations.any(1).sum(1) == counts+1+(starts[:, 0] != starts[:, 1])),
            "Block overlaps another object")


def objects(labels, locations):
    """Any tie fails that frame. Also count individual blocks independently of other tiles."""
    tied = (labels == 5).any(-1)
    truth = locations[:, 2:].any(1)
    found = labels == 4
    masks = ((labels == 1) | (labels == 3), (labels == 2) | (labels == 3), found)
    matches = [(m == t[:, None]).all(-1) & ~tied for m, t in
               zip(masks, (locations[:, 0], locations[:, 1], truth), strict=True)]
    kept, extra = found & truth[:, None], found & ~truth[:, None]
    agreed = (labels == labels[:, :1]).all(1)
    out = dict(tied_frames=tied.sum(1), block_tiles=truth.sum(1), block_tile_frames=4*truth.sum(1),
               kept_blocks=kept.all(1).sum(1), kept_block_frames=kept.sum((1, 2)),
               extra_blocks=extra.any(1).sum(1), extra_block_frames=extra.sum((1, 2)),
               blocks_mixed=(truth & ~agreed).sum(1))
    for i, name in enumerate(LABELS):
        if name != "block":
            out["blocks_to_"+name] = (truth & agreed & (labels[:, 0] == i)).sum(1)
    matches.append(np.logical_and.reduce(matches))
    for name, correct in zip(("cursor", "goal", "block", "exact"), matches, strict=True):
        out[name+"_frames"] = correct.sum(1)
        out[name+"_clips"] = correct.all(1)
    return out


def measure(frames, target, starts, actions):
    locations = starts[..., None] == np.arange(36)
    clean = target.astype(np.int16)
    delta = frames-clean
    board = delta[..., 16:, 8:56]
    edges, edge_error = vision.edges(clean[..., 16:, 8:56], board)
    occupied = locations.any(1)
    errors = np.abs(vision.tiles(delta)).sum((1, 3), dtype=np.int64)
    return dict(pixel_error=np.abs(delta).sum((1, 2, 3), dtype=np.int64),
                board_error=np.abs(board).sum((1, 2, 3), dtype=np.int64),
                object_error=(errors*occupied).sum(1), object_pixels=occupied.sum(1)*4*49,
                edges=edges, edge_error=edge_error, **objects(classify(frames), locations),
                **vision.commands(frames, delta, actions))


def feedback(trace, truth, lit, step, take):
    i = step-1
    h = {k: loop.history(truth[k][:step, take]) for k in
         ("board", "cursor", "goal", "block", "command", "joint")}
    h["lit"] = loop.history(truth["command"][:step, take & lit])
    h["unlit"] = loop.history(truth["command"][:step, take & ~lit])
    n = int(take.sum())
    change = trace["change"][i, take]
    return dict(history=h, change_mae=int(change.sum())/(n*loop.FULL),
                board_change_mae=int(trace["board_change"][i, take].sum())/(n*loop.BOARD),
                fixed=int((change == 0).sum()), two_cycle=int(trace["two_cycle"][i, take].sum()))


def score(frames, target, starts, counts, actions, trace=None, truth=None, step=None):
    array(frames, (len(target), 4, 64, 64), np.uint8, "frames")
    parts = []
    for i in range(0, len(frames), 96):
        s = slice(i, i+96)
        parts.append(measure(frames[s], target[s], starts[s], actions[s]))
    per = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    if trace is not None:
        for k in loop.COUNTS+loop.FLAGS[:-1]+loop.SUMS[:2]:
            require(np.array_equal(per[k], trace[k][step-1]), f"Trace differs at pass {step} for {k}")

    def subset(mask):
        row = vision.summarize(per, mask)
        if trace is not None:
            row.update(feedback(trace, truth, per["lit"], step, mask))
        return row

    result = subset(np.ones(len(counts), bool))
    result["by_count"] = {str(k): subset(counts == k) for k in np.unique(counts)}
    return result


def retained(h):
    return h["initial"] > 0 and 100*h["retained"] >= 99*h["initial"]


def stability(row):
    h = row["history"]
    checks = dict(boards=retained(h["board"]), commands=retained(h["lit"]),
                  unlit=row["unlit"] >= 100*row["false_positive"])
    return dict(stable=all(checks.values()), **checks)


def better(before, after):
    """Compare exact-board retention fractions without rounding."""
    a, b = (row["history"]["board"] for row in (before, after))
    return min(a["initial"], b["initial"]) > 0 and b["retained"]*a["initial"] > a["retained"]*b["initial"]


def decision(final, loops):
    def passed(row):
        return 100*row["exact_clips"] >= 99*row["clips"] and 100*row["command_correct"] >= 99*row["lit"]

    return dict(first_pass=all(passed(final[s]) for s in loops),
                stability={s: stability(rows["1000"]) for s, rows in loops.items()})


def read(path, key="frames"):
    with np.load(path, allow_pickle=False) as f:
        return f[key]


def run(out):
    from manyblocks import ARMS, SAVES, SIGMAS, LOOP

    n = 2*11*72
    with np.load(out/"samples.npz", allow_pickle=False) as f:
        target = array(f["target"], (n, 4, 64, 64), np.uint8, "target")
        starts, counts, actions = f["starts"], f["counts"], f["actions"]
    validate_layouts(starts, counts, actions)
    lit = actions != b"?"
    require(np.array_equal(counts, np.tile(np.repeat(np.arange(11), 72), 2))
            and np.array_equal(lit, np.arange(n) >= n//2), "Unexpected count or lighting order")
    data = target, starts, counts, actions
    ticks = {"Input": (0,), "Prior": (0,), **{a: SAVES for a in ARMS}}
    jobs = [(a, t, s) for a, values in ticks.items() for t in values for s in SIGMAS]
    arms, loops, decisions = {}, {}, {}

    def single(job):
        arm, tick, sigma = job
        x = (read(out/"samples.npz", f"input_{sigma}") if arm == "Input" else
             read(out/f"recon/{arm}_{tick}_{sigma}.npz"))
        return score(x, *data)

    # Each worker handles a separate image file. Collect results in fixed order.
    with ThreadPoolExecutor(3) as pool:
        for (a, t, s), row in zip(jobs, pool.map(single, jobs), strict=True):
            arms.setdefault(a, {}).setdefault(str(t), {})[str(s)] = row
            print(a, t, s, "exact", row["exact_clips"], "blocks", row["kept_blocks"], flush=True)
        require(arms["Input"]["0"]["0"]["exact_clips"] == n, "Clean input failed readback")
        for arm in ("Prior", *ARMS):
            tick = ticks[arm][-1]
            loops[arm] = {}
            for sigma in ("0", "25"):
                with np.load(out/f"trace_{arm}_{sigma}.npz", allow_pickle=False) as f:
                    trace = dict(f)
                loop.validate(trace, lit)
                truth = loop.cohorts(trace, lit)

                def repeat(step):
                    path = (out/f"recon/{arm}_{tick}_{sigma}.npz" if step == 1
                            else out/f"loop/{arm}_{sigma}_{step}.npz")
                    return score(read(path), *data, trace, truth, step)

                passes = (1, *LOOP)
                rows = loops[arm][sigma] = {}
                for step, row in zip(passes, pool.map(repeat, passes), strict=True):
                    rows[str(step)] = row
                    print(arm, sigma, step, row["history"]["board"], flush=True)
            decisions[arm] = decision(arms[arm][str(tick)], loops[arm])
    improved = all(better(loops["Prior"][s]["1000"], loops["Once"][s]["1000"]) for s in loops["Prior"])
    archive(out/"summary.json", dict(number=439, threshold=vision.THRESHOLD, arms=arms,
                                     loops=loops, decision=decisions, improved=improved), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
