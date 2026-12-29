"""C120. Causal permutation selection from one observed final answer per question."""
import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import torch

import cue_endpoints as c
import patch_logic as p
import recursive_reuse as r
import release_selector as t
import selector_swap as s


ARMS = ("Wait", "Timed", "Eager", "Fixed")
ONSETS = (17, 68, 124)  # Only the evaluator and Timed have access to these dates.
N = 192
MAPS = s.PERMS
DAMAGE = (MAPS != np.arange(4)).sum(1)
ORIGINAL = 0
SWAP = int(np.flatnonzero((MAPS == s.CHANGE).all(1))[0])
CANONICAL = np.array(p.PAIRS)
MAPPED = MAPS[:, CANONICAL]
PAIR = s.PAIR_ID[MAPPED[..., 0], MAPPED[..., 1]]
QUESTIONS = np.argwhere(~r.SAME)


class Selector:
    """The active map, a flag and 24 booleans suffice. No clock, answers or images are retained."""
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.active = ORIGINAL
        self.collect = False
        self.live = np.ones(24, dtype=bool)

    def predict(self, forecasts):
        return int(forecasts[self.active])

    def learn(self, forecasts, label, alarm=False):
        if self.arm == "Fixed":
            return
        if self.arm == "Timed":
            self.collect |= alarm
        elif forecasts[ORIGINAL] != label:
            self.collect = True
        if not self.collect:
            return
        self.live &= forecasts == label
        left = np.flatnonzero(self.live)
        if not len(left):
            raise ValueError("all permutations contradicted")
        if len(left) == 1:
            self.active = int(left[0])
        elif self.arm == "Eager" and not self.live[self.active]:
            self.active = int(left[np.argmin(DAMAGE[left])])


def replay(arm, forecasts, feedback):
    """An iterator supplies a single label after committing to this trial's map and forecast."""
    learner = Selector(arm)
    active = [learner.active]
    possible = [learner.live.copy()]
    reports = []
    for row in forecasts:
        prediction = learner.predict(row)
        label, alarm = next(feedback)
        learner.learn(row, label, alarm)
        reports.append(prediction)
        active.append(learner.active)
        possible.append(learner.live.copy())
    return dict(active=np.array(active, dtype=np.int8), live=np.array(possible),
                prediction=np.array(reports, dtype=np.int8))


def observations(labels, arm, boundary):
    for event, label in enumerate(labels, start=1):
        yield int(label), arm == "Timed" and event == boundary


def plan(seed):
    requests = r.schedule(seed+4000)[:N]
    assignment = np.random.default_rng(seed+5000).integers(16, size=(N, 2))
    flip = np.random.default_rng(seed+6000).integers(2, size=(N, 2))
    desired = c.ORDERS[2*requests+flip]
    symbols = s.symbol_key(seed, False)[desired]
    return dict(requests=requests, assignment=assignment, flip=flip, desired=desired, symbols=symbols)


def truths(assignment, desired):
    """Evaluator only. Calculate logical answers directly from bits for each possible world."""
    bits = p.TRUTH[assignment]
    new = MAPS[:, desired].transpose(1, 0, 2, 3)
    index = np.arange(len(bits))[:, None, None]
    chosen = bits[index[..., None], np.arange(2)[None, None, :, None], new]
    different = chosen[..., 0] != chosen[..., 1]
    return 1+different[:, :, 0].astype(np.int8)-different[:, :, 1]


def forecasts(upper_classes, picked):
    """No logical bit, role assignment hint or feedback enters these forecasts."""
    ordered = MAPS[:, picked]
    ids = s.PAIR_ID[ordered[..., 0], ordered[..., 1]]
    return upper_classes[np.arange(len(picked)), ids[:, :, 0], ids[:, :, 1]].T


def read_upper(upper, value, reverse):
    left, right = torch.broadcast_tensors(value[:, 0, :, None], value[:, 1, None, :])
    if reverse:
        left, right = right, left
    signals = torch.stack([left, right], -1).reshape(-1, 2)
    role = torch.ones_like(signals)
    role[:, 0] = -1
    words = torch.stack([signals, role, torch.ones_like(signals)], -1)
    return upper(words, words).argmax(-1).reshape(-1, 6, 6).numpy().astype(np.int8)


@torch.no_grad()
def visual(lower, upper, router, images, tiles, key):
    """For each question read one frame and two request tiles on each board."""
    n = len(images)
    frames = torch.from_numpy(images).double().reshape(2*n, 40, 40)
    plane = torch.cat([lower.encode(batch) for batch in frames.split(64)])
    patches = plane[:, lower.groups[:6]].reshape(-1, 8, 3)
    signals = (lower.receiver(patches, patches).reshape(n, 2, 6)/8).tanh()
    scores = router(torch.from_numpy(tiles).double())
    address = scores.argmax(-1).numpy()
    picked = c.ORDERS[c.pair_scores(scores).argmax(-1).numpy()]
    classes = read_upper(upper, signals, False)
    swapped = read_upper(upper, signals, True)
    reading = (plane[..., 0] < (18 if key == 11601 else 0)).reshape(n, 2, 16).numpy()
    return dict(marker_reading=reading[..., np.array(p.QUADS)], messages=signals.numpy(),
                scores=scores.numpy(), address=address, picked=picked, classes=classes,
                swapped=swapped, candidates=forecasts(classes, picked))


def online_input(seed, dest):
    design = plan(seed)
    selected, shown = [], []
    for board, fields in enumerate(r.make_source(seed+4000, N, False, train=True)):
        images, tiles, labels = c.render(fields)
        selected.append(images[np.arange(N), design["assignment"][:, board]])
        shown.append(tiles[np.arange(N)[:, None], design["symbols"][:, board]])
        np.savez(dest/f"single_{'AB'[board]}.npz", **fields, tiles=tiles, labels=labels)
    return design, np.stack(selected, 1), np.stack(shown, 1)


def full_read(args, seed, dest, lower, upper, router, original):
    key = t.origin(seed)
    name = "original" if original else "held"
    fields = r.make_source(seed if original else seed+4000, 24, True)
    r.save_source(dest, name, fields)
    data = r.prepare(lower, fields, key, t.KIND)
    r.save_bank(dest, name, data)
    predictions = r.predict(data, router, upper)
    np.savez(dest/f"{name}.npz", **predictions)
    if original:
        with np.load(args.history/f"pilot_{seed}"/"original.npz") as archive:
            for entry, array in archive.items():
                np.testing.assert_array_equal(predictions[entry], array)
    return data, predictions


def overlap(predicted, truth):
    """All held scenes, assignment pairs, permutations and cross-family questions."""
    a, b = QUESTIONS.T
    left, right = PAIR[:, a], PAIR[:, b]
    actual = predicted[:, :, left, right]
    expected = truth[:, :, left, right]
    equal = int((actual == expected).sum())
    i, j = np.triu_indices(24, 1)
    counts = np.stack([(row[:, i, :] == row[:, j, :]).sum(0) for row in actual])
    return equal, counts


def qualification(fitted, dest):
    # The diagnostic table is shown as a sequence of separate feedback events.
    sequence = np.r_[[0]*3, 17, np.delete(np.arange(256), 17)]
    a, b = PAIR[:, 0], PAIR[:, 2]
    guesses = fitted[0, :, a, b].T[sequence]
    assignment = np.stack([sequence//16, sequence % 16], 1)
    desired = np.broadcast_to(CANONICAL[[0, 2]], (len(sequence), 2, 2))
    answers = truths(assignment, desired)
    np.testing.assert_array_equal(guesses, answers)
    states = {}
    for condition, idx in (("same", ORIGINAL), ("change", SWAP)):
        labels = answers[:, idx].copy()
        labels[0] = answers[0, 0]
        for arm in ARMS:
            record = replay(arm, guesses, observations(labels, arm, 2))
            states[condition+"_"+arm] = dict(**record, labels=labels)
    saved = {f"{name}_{k}": v for name, row in states.items() for k, v in row.items()}
    np.savez(dest/"fixture.npz", candidates=guesses, **saved)
    return states


def setup(args, spec):
    gates = []

    def add(metric, group, value, count):
        gates.append(dict(metric=metric, group=group, value=float(value), count=int(count)))

    for seed in t.SEEDS:
        name = str(seed)
        key = t.origin(seed)
        dest = args.out/name
        dest.mkdir()
        lower = r.frozen(args, spec, key, t.KIND)
        upper, router = s.warm(args, seed)
        original, old = full_read(args, seed, dest, lower, upper, router, True)
        held, pred = full_read(args, seed, dest, lower, upper, router, False)
        design, frames, tiles = online_input(seed, dest)
        log = visual(lower, upper, router, frames, tiles, key)
        np.savez(dest/"visual.npz", frames=frames, tiles=tiles, **design, **log)
        bits = p.TRUTH[design["assignment"]]
        binary = bits[..., CANONICAL[:, 0]] ^ bits[..., CANONICAL[:, 1]]
        target = 1+binary[:, 0, :, None]-binary[:, 1, None, :]
        for k, role in enumerate("AB"):
            online = f"{seed} {role} single"
            off = f"{seed} {role} held"
            recovery = (log["marker_reading"][:, k] == bits[:, k, :, None]).all(-1)
            visible = design["desired"][:, k]
            addressed = log["address"][:, k] == visible
            accuracy = [(addressed & (visible == i)).sum() for i in range(4)]
            canonical = design["requests"][:, k]
            good = (log["picked"][:, k] == visible).all(-1)
            routes = np.bincount(canonical[good], minlength=6)
            add("worst marker", online, recovery.mean(0).min(), N)
            add("worst symbol", online, min(accuracy)/96, 96)
            add("worst route", online, routes.min()/32, 32)
            add("worst comparison", online, ((log["messages"][:, k]>0) == binary[:, k]).mean(0).min(), N)
            add("worst marker", off, held["markers"][:, k].mean((0, 1)).min(), 384)
            found = pred["addresses"][:, k] == np.argsort(s.symbol_key(seed, False))
            add("worst symbol", off, found.mean(0).min(), 24)
            add("worst route", off, (pred["routes"][:, k] == 2*np.arange(6)).mean(0).min(), 24)
            matches = (held["values"][:, k].numpy() > 0) == held["labels"][:, k]
            add("worst comparison", off, np.min(c.ordered_groups(np.repeat(matches, 2, -1)))/96, 96)
        original_target = r.targets(original["labels"])
        full = r.targets(held["labels"])
        for metric, field in (("original", "answers"), ("swapped", "swapped")):
            ordinary = metric == "original"
            add("C119 "+metric, name, (old[field] == (original_target if ordinary else 2-original_target)).sum(), 221184)
            current = log["classes" if ordinary else "swapped"]
            add("online "+metric, name, (current == (target if ordinary else 2-target)).sum(), 6912)
            hits = pred[field] == (full if ordinary else 2-full)
            add("held minimum "+metric, name, r.across_groups(hits, held["labels"], np.ones((6, 6), bool)), 1536)
        question = design["requests"]
        add("minimum question count", name, np.unique(question, axis=0, return_counts=True)[1].min(), 24)
        total, counts = overlap(pred["answers"], full)
        np.save(dest/"agreements.npy", counts)
        add("candidate matches", name, total, 3538944)
        add("admissible agreements", name, np.isin(counts, [96, 128]).sum(), counts.size)
        for n in (96, 128):
            add(f"overlap {n}", name, (counts == n).sum(), counts.size)
        tests = qualification(pred["answers"], dest)
        fixed = tests["change_Fixed"]
        wrong = fixed["prediction"] != fixed["labels"]
        add("fixed mistakes", name, wrong.sum(), 259)
        stable = [tests["same_"+arm] for arm in ARMS]
        add("stationary errors", name, sum((d["prediction"] != d["labels"]).sum() for d in stable), 1036)
        add("stationary changes", name, sum((d["active"] != ORIGINAL).sum() for d in stable), 1040)
        check = tests["change_Wait"]
        add("first mismatch", name, int(np.argmax(~check["live"][:, 0])), 259)
        add("first error", name, check["prediction"][3] != check["labels"][3], 1)
        add("untouched errors", name, (MAPS[check["active"], 2:] != [2, 3]).sum(), 520)
        for arm in ARMS[:3]:
            d = tests["change_"+arm]
            add("final true map", f"{seed} {arm}", (MAPS[d["active"][-1]] == s.CHANGE).sum(), 4)
            add("survivor count", f"{seed} {arm}", d["live"][-1].sum(), 24)
        r.same(lower, args.base/f"{key-300}_{t.KIND}_final.npz")
        print("setup", seed, "overlap counts", np.unique(counts, return_counts=True), "fixture errors", wrong.sum())
    p.save_json(args.out/"evidence.json", dict(spec_sha256=c.digest(args.spec), observations=gates))


def held_scores(output, wanted, selected):
    """Held masks use the original requests, equivalent under the same permutation on both roles."""
    i, j = PAIR[wanted], PAIR[selected]
    bits = p.TRUTH[:, CANONICAL[:, 0]] ^ p.TRUTH[:, CANONICAL[:, 1]]
    task = bits[:, i]
    expected = (1+task[:, None, :, None]-task[None, :, None, :]).reshape(256, 6, 6)
    right = (MAPS[selected] == MAPS[wanted])
    result = dict(addresses=int(48*right.sum()), ordered=int(48*right[CANONICAL].all(-1).sum()))
    for field in ("answers", "swapped"):
        prediction = output[field][:, :, j[:, None], j[None, :]]
        hits = prediction == (expected if field == "answers" else 2-expected)
        for name, mask in r.GROUPS.items():
            result[field+"_"+name] = int(hits[:, :, mask].sum())
    return result


def describe(record, candidates, actual, wanted, onset):
    past = onset-1
    chosen = record["active"]
    live = record["live"]
    wrong = record["prediction"] != actual
    post = np.arange(len(actual)) >= past
    changes = chosen[1:] != chosen[:-1]
    installed = chosen[1:][post]
    bad_install = changes[post] & (installed != wanted)
    original_wrong = np.flatnonzero(candidates[:, 0] != actual)
    seen = np.flatnonzero(live[1:].sum(1) == 1)
    final = np.flatnonzero(chosen[past:] != wanted)
    reveal = int(original_wrong[0]) if len(original_wrong) else None
    # A surviving candidate may predict the same class as a disqualified active map.
    support = np.stack([(live[:-1] & (candidates == k)).any(1) for k in range(3)], 1)
    admitted = support[np.arange(len(actual)), record["prediction"]]
    unanimous = support.sum(1) == 1
    trigger = np.arange(len(actual)) == reveal if reveal is not None else np.zeros(len(actual), bool)
    uncertain = wrong & post & ~trigger
    errors = dict(trigger=wrong & trigger, consensus=uncertain & unanimous,
                  excluded=uncertain & ~unanimous & ~admitted, possible=uncertain & ~unanimous & admitted)
    if not np.array_equal(sum(errors.values()), wrong & post):
        raise ValueError("incomplete mistake accounting")
    unaffected = MAPS[wanted] == np.arange(4)
    disturbed = (MAPS[chosen[past:]] != np.arange(4)) & unaffected
    incorrect = (chosen[:-1] != wanted) & (live[:-1].sum(1) == 1)
    stats = dict(active=int(chosen[-1]), moved=int(DAMAGE[wanted]),
                 detected=None if reveal is None else reveal+1-past,
                 identified=int(seen[0]+1-past) if len(seen) else None,
                 installed=0 if not len(final) else int(final[-1]+1) if chosen[-1] == wanted else None,
                 prior_errors=int(wrong[:past].sum()), prior_changes=int(changes[:past].sum()),
                 changes=int(changes[post].sum()), false_changes=int(bad_install.sum()),
                 stale=int((incorrect & post).sum()),
                 solved_errors=int((wrong & (live[:-1].sum(1)==1)).sum()),
                 untouched_by_corner=disturbed.sum(0).tolist(),
                 untouched_states=int(disturbed.any(1).sum()),
                 pair_errors=int(2*disturbed.any(1).sum()) if unaffected.sum()==2 else None)
    for width, field in ((48, "first48"), (len(actual), "rest")):
        scope = slice(past, past+width)
        stats[field] = {key: int(v[scope].sum()) for key, v in errors.items()}
        stats[field]["errors"] = int(wrong[scope].sum())
    return stats


def verdict(rows):
    for row in rows:
        arm = row["arm"]
        if row["prior_errors"] or row["prior_changes"]:
            return False
        if row["key"] == 0:
            if row["changes"] or row["rest"]["errors"]:
                return False
        elif arm in ("Wait", "Timed"):
            if not row["identified"] or row["identified"] > 24 or row["installed"] != row["identified"]:
                return False
            if row["false_changes"] or row["untouched_states"] or row["solved_errors"] or row["stale"]:
                return False
            held = row["held"]
            if held["addresses"] != 192 or held["ordered"] != 288:
                return False
            for field in ("answers", "swapped"):
                if held[field+"_withheld"] != 73728 or held[field+"_practiced"] != 147456:
                    return False
        elif arm == "Fixed" and not row["first48"]["errors"]:
            return False
    return True


def run(args, spec):
    begin = time.process_time()
    start = time.monotonic()
    rows = []
    for seed in t.SEEDS:
        dest = args.out/str(seed)
        key = t.origin(seed)
        lower = r.frozen(args, spec, key, t.KIND)
        upper, router = s.warm(args, seed)
        with np.load(dest/"visual.npz") as visual_log:
            design = plan(seed)
            for k, v in design.items():
                np.testing.assert_array_equal(visual_log[k], v)
            data = visual(lower, upper, router, visual_log["frames"], visual_log["tiles"], key)
            for k, v in data.items():
                np.testing.assert_array_equal(visual_log[k], v)
        r.same(lower, args.base/f"{key-300}_{t.KIND}_final.npz")
        guesses = data["candidates"]
        truth = truths(design["assignment"], design["desired"])
        held = {}
        traces = []
        labels = []
        predictions = {}
        with np.load(dest/"held.npz") as answers:
            for wanted in range(24):
                for onset in ONSETS:
                    current = truth[:, wanted].copy()
                    current[:onset-1] = truth[:onset-1, 0]
                    labels.append(current)
                    for arm in ARMS:
                        clock = time.process_time()
                        track = replay(arm, guesses, observations(current, arm, onset))
                        seconds = time.process_time()-clock
                        stats = describe(track, guesses, current, wanted, onset)
                        selected = stats["active"]
                        if (wanted, selected) not in held:
                            held[wanted, selected] = held_scores(answers, wanted, selected)
                        rows.append(dict(seed=seed, key=wanted, onset=onset, arm=arm,
                                         cpu=seconds, held=held[wanted, selected], **stats))
                        traces.append(track)
        for k in traces[0]:
            predictions[k] = np.stack([trace[k] for trace in traces])
        np.savez_compressed(dest/"history.npz", labels=labels, **predictions)
        print(seed, "verified input replay and recorded", len(traces), "histories")
    result = verdict(rows)
    p.save_json(args.out/"summary.json", dict(rows=rows, passed=result, maps=MAPS.tolist(),
                onsets=ONSETS, arms=ARMS, cpu=time.process_time()-begin, wall=time.monotonic()-start))
    print("decision", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("setup", "run"))
    for key in ("spec", "base", "selectors", "reference", "history", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    signal.alarm(780)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec = json.loads(args.spec.read_text())
    r.validate(args, spec)
    for source in ("reference", "history"):
        for file, expected in spec[source].items():
            if c.digest(getattr(args, source)/file) != expected:
                raise RuntimeError("archived input changed "+file)
    config = dict(command=[sys.executable, *sys.argv], cpu=True, threads=torch.get_num_threads(),
                  torch=torch.__version__, python=sys.version, numpy=np.__version__,
                  code_sha256=c.digest(__file__), spec_sha256=c.digest(args.spec),
                  revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    if args.stage == "setup":
        args.out.mkdir(exist_ok=False, parents=True)
    else:
        previous = json.loads((args.out/"setup.json").read_text())
        if any(config[k] != previous[k] for k in config if k not in ("command", "revision")):
            raise ValueError("setup changed")
        if not (args.out/"setup_verified.json").is_file():
            raise ValueError("check the setup first")
    with (args.out/(args.stage+".json")).open("x") as file:
        json.dump(config, file, indent=2)
    with torch.no_grad():
        if args.stage == "setup":
            setup(args, spec)
        else:
            run(args, spec)
