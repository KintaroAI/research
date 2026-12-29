"""C121. One unannounced permutation and independently corrupted end-answer feedback."""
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
import selector_online as x
import selector_swap as s


METHODS = ("Wait", "Retry", "Soft")
HAZARD = 1/192
THRESHOLD = .99
WORLDS = [(0, 0)]+[(k, d) for k in range(1, 24) for d in x.ONSETS]
DRAWS = (-1, 0, 1, 2, 3)


class Eliminate:
    """Original Wait until support empties. Then keep the last choice or reopen."""
    def __init__(self, retry):
        self.retry = retry
        self.active = 0
        self.collect = False
        self.empty = False
        self.support = np.ones(24, bool)

    def update(self, forecasts, answer):
        if self.empty or (not self.collect and forecasts[self.active] == answer):
            return False
        self.collect = True
        match = forecasts == answer
        self.support &= match
        reset = not self.support.any()
        if reset:
            if not self.retry:
                self.empty = True
                return True
            if not match.any():
                self.support[:] = True
                self.collect = False
                return True
            self.support[:] = match
        if self.support.sum() == 1:
            self.active = int(self.support.argmax())
        return reset


class Posterior:
    """No clock or feedback quality indicator. The 23 new address maps are absorbing states."""
    def __init__(self):
        self.active = 0
        self.support = np.zeros(24)
        self.support[0] = 1.

    def update(self, forecasts, answer):
        mass = self.support
        incoming = HAZARD*mass[0]
        mass[0] -= incoming
        mass[1:] += incoming/23
        mass *= np.where(forecasts == answer, .95, .025)
        mass /= mass.sum()
        candidate = int(mass.argmax())
        if mass[candidate] >= THRESHOLD:
            self.active = candidate
        return False


def rollout(method, forecasts, feedback):
    """Predict from the selected map before requesting this observation's one feedback label."""
    if method not in METHODS:
        raise ValueError(method)
    learner = Posterior() if method == "Soft" else Eliminate(method == "Retry")
    n = len(forecasts)
    active, predictions = np.zeros(n+1, np.int8), np.zeros(n, np.int8)
    flags = np.zeros(n, bool)
    states = np.empty((n+1, 24), dtype=learner.support.dtype)
    states[0] = learner.support
    for i, row in enumerate(forecasts):
        predictions[i] = row[learner.active]
        observed = next(feedback)
        flags[i] = learner.update(row, observed)
        active[i+1], states[i+1] = learner.active, learner.support
    return dict(active=active, prediction=predictions, evidence=states, empty=flags)


def direct(candidates, observed):
    """Qualification only. Expand every possible switch time into a separate latent history."""
    mass = np.zeros((len(observed)+1, 24))
    mass[0, 0] = 1.
    trajectory = [mass[0].copy()]
    for event, (row, y) in enumerate(zip(candidates, observed), 1):
        mass[event, 1:] = mass[0, 0]/192/23
        mass[0, 0] *= 191/192
        current = mass[:event+1]
        current[:, row == y] *= 38
        current /= current.sum()
        trajectory.append(current.sum(0))
    return np.asarray(trajectory)


def corrupt(values, draws):
    delta = np.where(draws == 0, 1, np.where(draws == 1, 2, 0))
    return ((values+delta) % 3).astype(np.int8)


def masks(seed):
    return np.stack([np.random.default_rng(seed+800000+i*1000).integers(40, size=x.N) for i in range(4)])


def fresh(seed, dest, lower, upper, router):
    """Keep the fitted visual system and key, regenerate every image and assignment."""
    base = seed+100000
    key = t.origin(seed)
    requests = r.schedule(base+4000)[:x.N]
    assignment = np.random.default_rng(base+5000).integers(16, size=(x.N, 2))
    flip = np.random.default_rng(base+6000).integers(2, size=(x.N, 2))
    desired = c.ORDERS[2*requests+flip]
    symbols = s.symbol_key(seed, False)[desired]
    source = r.make_source(base+4000, x.N, False, train=True)
    pictures, chosen = [], []
    for role, fields in enumerate(source):
        frames, all_tiles, labels = c.render(fields)
        pictures.append(frames[np.arange(x.N), assignment[:, role]])
        chosen.append(all_tiles[np.arange(x.N)[:, None], symbols[:, role]])
        np.savez(dest/f"single_{'AB'[role]}.npz", **fields, tiles=all_tiles, labels=labels)
    frames, tiles = np.stack(pictures, 1), np.stack(chosen, 1)
    design = dict(requests=requests, assignment=assignment, flip=flip, desired=desired, symbols=symbols)
    log = x.visual(lower, upper, router, frames, tiles, key)
    np.savez(dest/"visual.npz", frames=frames, tiles=tiles, **design, **log)

    held_source = r.make_source(base+4000, 24, True)
    r.save_source(dest, "held", held_source)
    held = r.prepare(lower, held_source, key, t.KIND)
    r.save_bank(dest, "held", held)
    pred = r.predict(held, router, upper)
    np.savez(dest/"held.npz", **pred)
    return design, log, held, pred


def visual_checks(add, seed, design, log, held, pred, dest):
    name = str(seed+100000)
    bits = p.TRUTH[design["assignment"]]
    binary = bits[..., x.CANONICAL[:, 0]] ^ bits[..., x.CANONICAL[:, 1]]
    target = 1+binary[:, 0, :, None]-binary[:, 1, None, :]
    for i, role in enumerate("AB"):
        on, off = f"{name} {role} single", f"{name} {role} held"
        correct = (log["marker_reading"][:, i] == bits[:, i, :, None]).all(-1)
        visible = design["desired"][:, i]
        symbol = log["address"][:, i] == visible
        routes = (log["picked"][:, i] == visible).all(-1)
        pairs = design["requests"][:, i]
        add("worst marker", on, correct.mean(0).min(), x.N)
        add("worst symbol", on, min(symbol[visible == k].mean() for k in range(4)), 96)
        add("worst route", on, min(routes[pairs == k].mean() for k in range(6)), 32)
        add("worst comparison", on, ((log["messages"][:, i]>0) == binary[:, i]).mean(0).min(), x.N)
        add("worst marker", off, held["markers"][:, i].mean((0, 1)).min(), 384)
        found = pred["addresses"][:, i] == np.argsort(s.symbol_key(seed, False))
        add("worst symbol", off, found.mean(0).min(), 24)
        add("worst route", off, (pred["routes"][:, i] == 2*np.arange(6)).mean(0).min(), 24)
        matches = (held["values"][:, i].numpy() > 0) == held["labels"][:, i]
        add("worst comparison", off, np.min(c.ordered_groups(np.repeat(matches, 2, -1)))/96, 96)
    full = r.targets(held["labels"])
    for metric, field in (("original", "answers"), ("swapped", "swapped")):
        ordinary = metric == "original"
        current = log["classes" if ordinary else "swapped"]
        add("online "+metric, name, (current == (target if ordinary else 2-target)).sum(), 6912)
        hits = pred[field] == (full if ordinary else 2-full)
        add("held minimum "+metric, name, r.across_groups(hits, held["labels"], np.ones((6, 6), bool)), 1536)
    add("minimum question count", name, np.unique(design["requests"], axis=0, return_counts=True)[1].min(), 24)
    total, counts = x.overlap(pred["answers"], full)
    np.save(dest/"agreements.npy", counts)
    add("candidate matches", name, total, 3538944)
    add("admissible agreements", name, np.isin(counts, [96, 128]).sum(), counts.size)
    for n in (96, 128):
        add(f"overlap {n}", name, (counts == n).sum(), counts.size)


def fixture(add, seed, pred, dest):
    original = x.qualification(pred["answers"], dest)
    guesses = np.load(dest/"fixture.npz")["candidates"]
    name = str(seed)
    bank = {}
    errors = []
    for phase in ("same", "change"):
        ref = original[phase+"_Wait"]
        group = f"{seed} {phase}"
        for typ in ("clean", "impossible"):
            seen = ref["labels"].copy()
            if typ == "impossible":
                seen[0] = (seen[0]+1)%3
            bank[f"{phase}_{typ}_labels"] = seen
            initial = 0
            for method in METHODS:
                result = rollout(method, guesses, iter(seen))
                active = result["active"]
                bank.update({f"{phase}_{typ}_{method}_{k}": v for k, v in result.items()})
                section = f"{group} {typ} {method}"
                if method == "Soft":
                    explicit = direct(guesses, seen)
                    bank[f"{phase}_{typ}_direct"] = explicit
                    errors.append(np.abs(explicit-result["evidence"]))
                    if phase == "change" and typ == "impossible":
                        prior = np.r_[191/192, np.full(23, 1/192/23)]
                        add("impossible prior", name, abs(result["evidence"][1]-prior).max(), 24)
                if method == "Wait" and typ == "clean":
                    add("C120 choices", group, (active == ref["active"]).sum(), 260)
                    add("C120 forecasts", group, (result["prediction"] == ref["prediction"]).sum(), 259)
                if phase == "same":
                    add("unchanged fixture", section, (active == 0).sum(), 260)
                elif method != "Wait" or typ == "clean":
                    add("learned fixture", section, (x.MAPS[active[-1]] == s.CHANGE).sum(), 4)
                    add("protected fixture", section, (x.MAPS[active, 2:] == [2, 3]).sum(), 520)
                else:
                    empty = np.flatnonzero(result["empty"])
                    add("first empty", name, int(empty[0]+1) if len(empty) else 0, 259)
                    add("retained old", name, (active == 0).sum(), 260)
                initial += int(result["prediction"][0] == ref["labels"][0])
            if typ == "impossible":
                add("first forecast before error", group, initial, 3)
    add("posterior error", name, np.max(errors), np.size(errors))
    np.savez(dest/"diagnostic.npz", **bank)


def setup(args, spec):
    gates = []

    def add(metric, group, value, count):
        gates.append(dict(metric=metric, group=group, value=float(value), count=int(count)))

    inputs = np.arange(3)[:, None]
    mixed = corrupt(inputs, np.arange(40))
    clean = corrupt(inputs, np.full(40, 39))
    np.savez(args.out/"channel.npz", mixed=mixed, clean=clean)
    for k in range(3):
        ideal = [((k+i)%3) for i in (1, 2)]+[k]*38
        add("channel counts", str(k), (mixed[k] == ideal).sum(), 40)
        add("identity channel", str(k), (clean[k] == k).sum(), 40)
    events = []
    for seed in t.SEEDS:
        dest = args.out/str(seed)
        dest.mkdir()
        key = t.origin(seed)
        lower = r.frozen(args, spec, key, t.KIND)
        upper, router = s.warm(args, seed)
        design, log, held, pred = fresh(seed, dest, lower, upper, router)
        visual_checks(add, seed, design, log, held, pred, dest)
        fixture(add, seed, pred, dest)
        draws = masks(seed)
        np.save(dest/"draws.npy", draws)
        checker = np.array([np.random.Generator(np.random.PCG64(seed+800000+d*1000)).integers(40, size=192)
                            for d in range(4)])
        add("noise draws", str(seed), (draws == checker).sum(), 768)
        altered = draws < 2
        events.append(altered)
        add("start flips", str(seed), sum(altered[:, d-1:d+23].sum() for d in x.ONSETS), 288)
        r.same(lower, args.base/f"{key-300}_{t.KIND}_final.npz")
        print(seed, "preflight complete", "flips per noise draw", altered.sum(1).tolist())
    altered = np.stack(events)
    for date in x.ONSETS:
        add("window flips", str(date), altered[..., date-1:date+23].sum(), 384)
    add("early flips", "all", altered[..., :16].sum(), 256)
    p.save_json(args.out/"evidence.json", dict(spec_sha256=c.digest(args.spec), observations=gates))


def first(flags):
    found = np.flatnonzero(flags)
    return int(found[0]+1) if len(found) else None


def metrics(trace, method, truth, observed, key, onset):
    """Use only true labels for the answer scores. Keep predictions after exact support empties."""
    offset = onset-1 if onset else 0
    chosen = trace["active"]
    wrong = trace["prediction"] != truth
    flips = truth != observed
    changes = chosen[:-1] != chosen[1:]
    current = chosen[offset:]
    unsettled = np.flatnonzero(current != key)
    move = current[:-1] != current[1:]
    same = x.MAPS[key] == np.arange(4)
    damage = (x.MAPS[current] != np.arange(4)) & same
    period = slice(offset, offset+48)
    delay = None if chosen[-1] != key else int(unsettled[-1]+1) if len(unsettled) else 0
    return dict(active=int(chosen[-1]), moved=int((~same).sum()), installed=delay,
                first_change=first(move), first_correct=first(current[1:] == key),
                changes=int(move.sum()), bad_choices=int((move & (current[1:] != key)).sum()),
                departures=int((move & (current[:-1] == key)).sum()), prior_changes=int(changes[:offset].sum()),
                prior_errors=int(wrong[:offset].sum()), errors48=int(wrong[period].sum()),
                post_errors=int(wrong[offset:].sum()), total_errors=int(wrong.sum()),
                flips=int(flips.sum()), flips24=int(flips[offset:offset+24].sum()),
                untouched_by_corner=damage.sum(0).tolist(), untouched_states=int(damage.any(1).sum()),
                pair_errors=int(2*damage.any(1).sum()) if same.sum()==2 else None,
                empties=int(trace["empty"].sum()), first_empty=first(trace["empty"]),
                true_p24=float(trace["evidence"][offset+24, key]) if method=="Soft" else None)


def stable(row, budget):
    return row["installed"] is not None and row["installed"] <= budget


def profile(rows):
    changed = [r for r in rows if r["key"]]
    eligible = [r for r in changed if r["moved"]<4]
    same = [r for r in rows if not r["key"]]
    delays = [r["installed"] for r in changed if r["installed"] is not None]
    return dict(histories=len(changed), stable24=sum(stable(r, 24) for r in changed),
                stable48=sum(stable(r, 48) for r in changed), final_correct=len(delays),
                protected=sum(r["untouched_states"] == 0 for r in eligible), eligible=len(eligible),
                stationary=len(same), false_stationary=sum(r["changes"]>0 for r in same),
                false_prior=sum(r["prior_changes"]>0 for r in changed),
                errors48=sum(r["errors48"] for r in changed), total48=48*len(changed),
                empty=sum(r["empties"]>0 for r in changed),
                median_delay=float(np.median(delays)) if delays else None)


def verdict(rows):
    summaries = {}
    valid, passed = True, True
    for condition in ("clean", "noisy"):
        selected = [v for v in rows if v["condition"] == condition]
        table = {m: profile([v for v in selected if v["arm"] == m]) for m in METHODS}
        summaries[condition] = table
        old = table["Wait"]
        if condition == "clean":
            valid = (old["stable24"] == old["histories"] and old["protected"] == old["eligible"]
                     and old["false_prior"] == old["false_stationary"] == 0)
        soft = table["Soft"]
        passed &= (soft["protected"] >= .99*soft["eligible"] and soft["false_stationary"] == soft["false_prior"] == 0)
        for seed in t.SEEDS:
            sample = [v for v in selected if v["seed"] == seed and v["key"]]
            target = profile([v for v in sample if v["arm"] == "Soft"])
            exact = profile([v for v in sample if v["arm"] == "Wait"])
            passed &= target["stable24"] >= .95*target["histories"]
            if condition == "noisy":
                passed &= target["errors48"] < exact["errors48"]
    return summaries, valid, bool(valid and passed)


def run(args, spec):
    begin = time.process_time()
    wall = time.monotonic()
    rows = []
    for seed in t.SEEDS:
        dest = args.out/str(seed)
        key = t.origin(seed)
        lower = r.frozen(args, spec, key, t.KIND)
        upper, router = s.warm(args, seed)
        with np.load(dest/"visual.npz") as camera:
            replay = x.visual(lower, upper, router, camera["frames"], camera["tiles"], key)
            for k, v in replay.items():
                np.testing.assert_array_equal(camera[k], v)
            answers = x.truths(camera["assignment"], camera["desired"])
        r.same(lower, args.base/f"{key-300}_{t.KIND}_final.npz")
        candidates = replay["candidates"]
        noise = masks(seed)
        np.testing.assert_array_equal(noise, np.load(dest/"draws.npy"))
        audit = {m: [] for m in METHODS}
        feedback = []
        scores = {}
        with np.load(dest/"held.npz") as held:
            for draw in DRAWS:
                for wanted, onset in WORLDS:
                    truth = answers[:, wanted].copy()
                    if onset:
                        truth[:onset-1] = answers[:onset-1, 0]
                    observed = truth.copy() if draw < 0 else corrupt(truth, noise[draw])
                    feedback.append(np.stack([truth, observed]))
                    for arm in METHODS:
                        start = time.process_time()
                        trace = rollout(arm, candidates, iter(observed))
                        seconds = time.process_time()-start
                        audit[arm].append(trace)
                        stats = metrics(trace, arm, truth, observed, wanted, onset)
                        saved = (wanted, stats["active"])
                        if saved not in scores:
                            scores[saved] = x.held_scores(held, *saved)
                        rows.append(dict(seed=seed, key=wanted, onset=onset, draw=draw, arm=arm,
                                         condition="clean" if draw < 0 else "noisy", cpu=seconds,
                                         held=scores[saved], **stats))
        np.save(dest/"feedback.npy", feedback)
        for name, records in audit.items():
            np.savez_compressed(dest/f"{name}.npz", **{k: np.stack([v[k] for v in records]) for k in records[0]})
        print(seed, "stored", len(feedback)*3, "replays and checked", len(scores), "held combinations")
    profiles, qualified, passed = verdict(rows)
    p.save_json(args.out/"summary.json", dict(rows=rows, profiles=profiles, maps=x.MAPS.tolist(), arms=METHODS,
                onsets=x.ONSETS, qualified=qualified, passed=passed, cpu=time.process_time()-begin,
                wall=time.monotonic()-wall))
    print("qualified", qualified, "decision", passed, profiles)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("setup", "run"))
    for key in ("spec", "base", "selectors", "reference", "history", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    signal.alarm(820)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec = json.loads(args.spec.read_text())
    r.validate(args, spec)
    for field in ("reference", "history"):
        for filename, expected in spec[field].items():
            if c.digest(getattr(args, field)/filename) != expected:
                raise ValueError("archived input changed "+filename)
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
