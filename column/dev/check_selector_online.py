"""C120 numerical reconstruction. No PyTorch or selector implementation imports."""
import argparse
import itertools
import json
from pathlib import Path
import time

import numpy as np

import check_patch_logic as p
import check_cue_endpoints as c
import check_recursive_reuse as r
import check_selector_swap as q
from check_release_selector import ORIGINS
from check_patch_logic import load, require

equal = np.testing.assert_array_equal
POLICIES = ["Wait", "Timed", "Eager", "Fixed"]
DATES = [17, 68, 124]
PERM = list(itertools.permutations((0, 1, 2, 3)))
NAMES = np.asarray(PERM)
PAIR = {pair: i//2 for i, pair in enumerate(c.ROUTES)}
FOREIGN = [(i, j) for i in range(6) for j in range(6) if i//2 != j//2]
TABLE = [[PAIR[perm[a], perm[b]] for a, b in p.PAIRS] for perm in PERM]
MOVED = [sum(v != k for k, v in enumerate(perm)) for perm in PERM]
BY_EDIT = sorted(range(24), key=lambda i: (MOVED[i], PERM[i]))


def read_grid(upper, value, backward):
    n = len(value)
    inputs = np.ones((n, 6, 6, 2, 3))
    inputs[..., 0, 1] = -1
    inputs[..., int(backward), 0] = value[:, 0, :, None]
    inputs[..., int(not backward), 0] = value[:, 1, None, :]
    x = inputs.reshape(-1, 2, 3)
    return p.cell(x, x, "upper", upper).argmax(-1).reshape(-1, 6, 6)


def single(args, seed, key, upper, router, dest, add):
    v = load(dest/"visual.npz")
    requests = q.schedule(seed+4000, 8)
    axes = np.random.Generator(np.random.PCG64(seed+6000)).integers(0, 2, (192, 2))
    assignments = np.random.Generator(np.random.PCG64(seed+5000)).integers(0, 16, (192, 2))
    expected = np.asarray(c.ROUTES)[requests*2+axes]
    symbol = np.argsort(c.DESTINATION[key-200])[expected]
    equal(v["requests"], requests)
    equal(v["flip"], axes)
    equal(v["assignment"], assignments)
    equal(v["desired"], expected)
    equal(v["symbols"], symbol)
    freq = [(requests == item).all(1).sum() for item in FOREIGN]
    equal(freq, [8]*24)
    add("minimum question count", str(seed), min(freq), 24)
    frames = r.independent_data(dest, "single", seed+4000, 0, 192, True)
    banks, parts, observed = [], [], []
    ar = np.arange(192)
    for side, name in enumerate("AB"):
        group = f"{seed} {name} single"
        frame, truth, target, tiles = frames[side]
        case = assignments[:, side]
        chosen = frame[16*ar+case]
        equal(chosen, v["frames"][:, side])
        equal(tiles[ar[:, None], symbol[:, side]], v["tiles"][:, side])
        weights = load(args.base/f"{key-300}_Contrast_final.npz")
        plane, logits = p.forward(chosen, weights)
        flags = plane[..., 0] < (18 if key == 11601 else 0)
        flags = flags.reshape(192, 2, 2, 2, 2).swapaxes(2, 3).reshape(192, 4, 4)
        equal(flags, v["marker_reading"][:, side])
        correct = (flags == truth[ar, case, :, None]).all(-1)
        add("worst marker", group, correct.sum(0).min()/192, 192)
        values = np.tanh(logits[:, :6]/8)
        r.close(values, v["messages"][:, side])
        bits = target[ar, case, ::2]
        add("worst comparison", group, ((values>0) == bits).mean(0).min(), 192)
        banks.append(bits)
        parts.append(values)
        all_scores, _ = c.route(key-200, router, tiles)
        raw = all_scores[ar, 2*requests[:, side]+axes[:, side]]
        r.close(raw, v["scores"][:, side])
        picked = np.asarray(c.ROUTES)[q.pairs(raw).argmax(-1)]
        equal(picked, v["picked"][:, side])
        equal(raw.argmax(-1), v["address"][:, side])
        requested = expected[:, side]
        accuracies = []
        for corner in range(4):
            mask = requested == corner
            require(mask.sum() == 96, "symbol coverage")
            accuracies.append((raw.argmax(-1)[mask] == corner).mean())
        add("worst symbol", group, min(accuracies), 96)
        choices = (picked == requested).all(1)
        add("worst route", group, min(choices[requests[:, side]==j].mean() for j in range(6)), 32)
        observed.append(picked)
    ia, ib = banks
    value = np.stack(parts, 1)
    grid = read_grid(upper, value, False)
    swapped = read_grid(upper, value, True)
    equal(grid, v["classes"])
    equal(swapped, v["swapped"])
    target = r.three_way(ia[:, :, None], ib[:, None, :])
    add("online original", str(seed), (grid == target).sum(), 6912)
    add("online swapped", str(seed), (swapped == 2-target).sum(), 6912)
    predictions, labels = [], []
    for k, mapping in enumerate(PERM):
        occupied = []
        for routes in observed:
            occupied.append([PAIR[mapping[a], mapping[b]] for a, b in routes])
        predictions.append(grid[ar, occupied[0], occupied[1]])
        labels.append(r.three_way(ia[ar, np.asarray(TABLE[k])[requests[:, 0]]],
                                  ib[ar, np.asarray(TABLE[k])[requests[:, 1]]]))
    equal(np.stack(predictions, 1), v["candidates"])
    return np.stack(predictions, 1), np.stack(labels, 1)


def full(args, spec, seed, key, upper, router, dest, name, add):
    source = seed if name == "original" else seed+4000
    scenes = r.independent_data(dest, name, source, 1, 24)
    bank = r.read_lower(args, spec, scenes, dest, name, key, "Contrast")
    saved = load(dest/f"{name}.npz")
    stats, missing, _, routes, hits = r.examine(saved, key, bank, upper, router, False)
    require(not missing and stats["passes"], "held image failure")
    if name == "original":
        archived = load(args.history/f"pilot_{seed}"/"original.npz")
        for k, arr in archived.items():
            equal(saved[k], arr)
    for label, metric in (("original", "right"), ("swapped", "swap_right")):
        successes = sum(stats[group][metric] for group in ("withheld", "practiced"))
        if name == "original":
            add("C119 "+label, str(seed), successes, 221184)
        else:
            require(successes == 221184, "held prediction")
            add("held minimum "+label, str(seed), successes//144, 1536)
    if name == "held":
        for i, role in enumerate("AB"):
            values, markers, bits, labels, _ = bank[i]
            g = f"{seed} {role} held"
            add("worst marker", g, markers.mean((0, 1)).min(), 384)
            add("worst symbol", g, hits[i].mean(0).min(), 24)
            add("worst route", g, (routes[i] == 2*np.arange(6)).mean(0).min(), 24)
            good = np.repeat((values>0) == labels, 2, 2)
            add("worst comparison", g, np.min(c.minimum_groups(good, bits))/96, 96)
    return bank, saved


def overlap(seed, dest, bank, predictions, add):
    left, right = r.paired_labels(bank)
    counts = np.load(dest/"agreements.npy")
    equal(counts.shape, (24, 276, 24))
    total = 0
    for i, (a, b) in enumerate(FOREIGN):
        actual = []
        for mapping in TABLE:
            l, j = mapping[a], mapping[b]
            y = r.three_way(left[:, l], right[:, j])
            selected = predictions["answers"][:, :, l, j]
            total += int((y == selected).sum())
            actual.append(selected)
        expected = [(x == y).sum(1) for x, y in itertools.combinations(actual, 2)]
        equal(np.asarray(expected).T, counts[:, :, i])
    add("candidate matches", str(seed), total, 3538944)
    a, b = ((counts==level).sum() for level in (96, 128))
    add("admissible agreements", str(seed), a+b, counts.size)
    add("overlap 96", str(seed), a, counts.size)
    add("overlap 128", str(seed), b, counts.size)


def compatible(guesses, labels, arm, onset):
    """Enumerate all legal switch dates and union the compatible keys, using prefix error sums."""
    n = len(guesses)
    mistakes = np.zeros((n+1, 24), dtype=int)
    mistakes[1:] = (guesses != labels[:, None]).cumsum(0)
    allowed = np.ones_like(mistakes, dtype=bool)
    if arm == "Fixed":
        return allowed
    if arm == "Timed":
        allowed[onset:] = mistakes[onset:] == mistakes[onset-1]
        return allowed
    signals = np.nonzero(mistakes[:, 0])[0]
    if len(signals):
        first = signals[0]
        # A legal switch has an error-free identity prefix, followed by a
        # suffix producing all labels up to and including the current step.
        starts = np.flatnonzero(mistakes[:first, 0] == 0)
        fits = mistakes[first:, None, :] == mistakes[starts]
        allowed[first:] = fits.any(1)
    return allowed


def decisions(live, arm):
    if arm != "Eager":
        return np.where(live.sum(1)==1, live.argmax(1), 0)
    choices = [0]
    for row in live[1:]:
        prior = choices[-1]
        choices.append(prior if row[prior] else next(i for i in BY_EDIT if row[i]))
    return np.asarray(choices)


def replay(v, guesses, target, arm, onset):
    can = compatible(guesses, target, arm, onset)
    require(can.any(1).all(), "empty compatible set")
    equal(can, v["live"])
    actions = decisions(can, arm)
    equal(actions, v["active"])
    equal(guesses[np.arange(len(guesses)), actions[:-1]], v["prediction"])
    return can, actions


def fixture(seed, dest, output, add):
    d = load(dest/"fixture.npz")
    answers = np.zeros((259, 24), dtype=int)
    for i, row in enumerate(TABLE):
        grid = output["answers"][0, :, row[0], row[2]]
        answers[:, i] = np.r_[grid[0], grid[0], grid[0], grid[17], grid[:17], grid[18:]]
    equal(d["candidates"], answers)
    mistakes, moves = 0, 0
    for arm in POLICIES:
        for condition, label in (("same", 0), ("change", PERM.index((1, 0, 2, 3)))):
            record = {k: d[f"{condition}_{arm}_{k}"] for k in ("labels", "live", "active", "prediction")}
            labels = answers[:, label].copy()
            labels[0] = answers[0, 0]
            equal(record["labels"], labels)
            eligible, choices = replay(record, answers, labels, arm, 2)
            wrong = record["prediction"] != labels
            if condition == "same":
                moves += int((choices != 0).sum())
                mistakes += int(wrong.sum())
            elif arm == "Fixed":
                add("fixed mistakes", str(seed), wrong.sum(), 259)
            else:
                add("survivor count", f"{seed} {arm}", eligible[-1].sum(), 24)
                add("final true map", f"{seed} {arm}", (NAMES[choices[-1]] == NAMES[label]).sum(), 4)
                if arm == "Wait":
                    add("first mismatch", str(seed), np.flatnonzero(wrong)[0]+1, 259)
                    add("first error", str(seed), wrong[3], 1)
                    add("untouched errors", str(seed), (NAMES[choices][:, 2:] != [2, 3]).sum(), 520)
    add("stationary errors", str(seed), mistakes, 1036)
    add("stationary changes", str(seed), moves, 1040)


def inspect_inputs(args, spec, seed, key, add, original=True):
    dest = args.out/str(seed)
    upper, router = q.old_weights(args, seed)
    current = r.selector(args, spec, key, "Contrast", 512)
    for k, v in current.items():
        equal(v, router[k])
    predicted, target = single(args, seed, key, upper, router, dest, add)
    if original:
        full(args, spec, seed, key, upper, router, dest, "original", add)
    bank, output = full(args, spec, seed, key, upper, router, dest, "held", add)
    if original:
        overlap(seed, dest, bank, output, add)
        fixture(seed, dest, output, add)
    return predicted, target, bank, output


def setup(args, spec):
    raw = json.loads((args.out/"evidence.json").read_text())
    require(raw["spec_sha256"] == r.digest(args.spec), "spec")
    checks = {(item["metric"], item["group"]): (item["value"], item["count"]) for item in raw["observations"]}
    n = len(checks)
    require(n == len(raw["observations"]), "duplicate checks")

    def compare(metric, group, value, count):
        equal(checks.pop((metric, group)), (value, count))

    for seed, key in ORIGINS.items():
        inspect_inputs(args, spec, seed, key, compare)
        print(seed, "single observations, held outputs and timing fixture verified")
    require(not checks, "unverified observations")
    return dict(observations=n, agreements=4*158976, candidate_answers=4*3538944,
                held_answers_per_order=8*221184, sampled_answers_per_order=4*6912, fixture_trials=4*259*8)


def endpoint_accuracy(bank, output, wanted, selected):
    left, right = r.paired_labels(bank)
    answer = {}
    for group in ("withheld", "practiced"):
        correct = 0
        swapped = 0
        for i, j in itertools.product(range(6), repeat=2):
            if r.family(i, j) != group:
                continue
            goal = r.three_way(left[:, TABLE[wanted][i]], right[:, TABLE[wanted][j]])
            a, b = TABLE[selected][i], TABLE[selected][j]
            correct += int((output["answers"][:, :, a, b] == goal).sum())
            swapped += int((output["swapped"][:, :, a, b] == 2-goal).sum())
        answer["answers_"+group] = correct
        answer["swapped_"+group] = swapped
    actual = NAMES[selected][output["addresses"]]
    desired = NAMES[wanted][output["addresses"]]
    answer["addresses"] = int((actual == desired).sum())
    path = np.asarray(c.ROUTES)[output["routes"]]
    answer["ordered"] = int((NAMES[selected][path] == NAMES[wanted][path]).all(-1).sum())
    return answer


def check_summary(row, guesses, truth, chosen, live):
    onset = row["onset"]
    target = row["key"]
    change = onset-1
    active = chosen[change:]
    differences = np.diff(chosen) != 0
    stale = solved = 0
    seen = np.flatnonzero(guesses[:, 0] != truth)
    first = int(seen[0]) if len(seen) else None
    ready = next((i for i, v in enumerate(live[onset:]) if sum(v)==1), None)
    missing = next((i for i in range(len(active)-1, -1, -1) if active[i] != target), -1)
    stable = None if missing+1 == len(active) else missing+1
    expected = dict(moved=MOVED[target], active=int(chosen[-1]),
                    detected=None if first is None else first-change+1,
                    identified=None if ready is None else ready+1, installed=stable,
                    prior_changes=int(differences[:change].sum()), changes=int(differences[change:].sum()),
                    false_changes=int((active[1:][np.diff(active)!=0] != target).sum()))
    loss = np.zeros((len(active), 4), dtype=bool)
    for j in range(4):
        if PERM[target][j] == j:
            loss[:, j] = NAMES[active, j] != j
    expected["untouched_by_corner"] = loss.sum(0).tolist()
    expected["untouched_states"] = int(loss.any(1).sum())
    if MOVED[target] == 2:
        a, b = [k for k, v in enumerate(PERM[target]) if k == v]
        count = 0
        for i, j in ((a, b), (b, a)):
            count += int(((NAMES[active, i] != i) | (NAMES[active, j] != j)).sum())
        expected["pair_errors"] = count
    else:
        expected["pair_errors"] = None
    buckets = {s: dict(errors=0, trigger=0, consensus=0, excluded=0, possible=0) for s in ("first48", "rest")}
    prior = 0
    for i, choice in enumerate(chosen[:-1]):
        predicted = guesses[i, choice]
        known = live[i].sum() == 1
        if known and choice != target and i>=change:
            stale += 1
        if predicted == truth[i]:
            continue
        if known:
            solved += 1
        if i < change:
            prior += 1
            continue
        supports = set(guesses[i, live[i]])
        category = "possible"
        if i == first:
            category = "trigger"
        elif len(supports) == 1:
            category = "consensus"
        elif predicted not in supports:
            category = "excluded"
        for field in (["first48", "rest"] if i < change+48 else ["rest"]):
            buckets[field]["errors"] += 1
            buckets[field][category] += 1
    expected.update(**buckets, prior_errors=prior, solved_errors=solved, stale=stale)
    for key, value in expected.items():
        require(value == row[key], f"summary discrepancy {key} {value} {row[key]}")


def run(args, spec):
    archive = json.loads((args.out/"summary.json").read_text())
    equal(archive["maps"], NAMES)
    equal(archive["arms"], POLICIES)
    equal(archive["onsets"], DATES)
    require(len(archive["rows"]) == 1152, "missing histories")
    success = True
    seen = 0
    evaluations = 0
    for seed, key in ORIGINS.items():
        guesses, answers, bank, output = inspect_inputs(args, spec, seed, key, lambda *args: None, False)
        traces = load(args.out/str(seed)/"history.npz")
        cache = {}
        for index, (wanted, date) in enumerate(itertools.product(range(24), DATES)):
            labels = np.r_[answers[:date-1, 0], answers[date-1:, wanted]]
            equal(traces["labels"][index], labels)
            for i, arm in enumerate(POLICIES):
                log = {k: traces[k][4*index+i] for k in ("active", "prediction", "live")}
                row = archive["rows"][seen]
                seen += 1
                require([row[k] for k in ("seed", "key", "onset", "arm")] == [seed, wanted, date, arm], "ordering")
                live, chosen = replay(log, guesses, labels, arm, date)
                check_summary(row, guesses, labels, chosen, live)
                current = int(chosen[-1])
                if (wanted, current) not in cache:
                    cache[wanted, current] = endpoint_accuracy(bank, output, wanted, current)
                require(row["held"] == cache[wanted, current], "final held scores")
                success &= not row["prior_changes"] and not row["prior_errors"]
                if not wanted:
                    success &= bool((chosen == 0).all() and (log["prediction"] == labels).all())
                elif arm in ("Wait", "Timed"):
                    active = chosen[date-1:]
                    unique = live[date-1:].sum(1) == 1
                    success &= bool(unique[24] and (active[unique] == wanted).all()
                                    and (active[~unique] == 0).all() and not row["untouched_states"]
                                    and not row["solved_errors"] and row["held"]["ordered"] == 288
                                    and row["held"]["addresses"] == 192)
                    for name in ("answers", "swapped"):
                        success &= row["held"][name+"_practiced"] + row["held"][name+"_withheld"] == 221184
                elif arm == "Fixed":
                    success &= bool((log["prediction"][date-1:date+47] != labels[date-1:date+47]).any())
        evaluations += len(cache)
        print(seed, "compatible histories, all decisions and endpoints verified")
    require(success == archive["passed"], "decision")
    return dict(histories=seen, forecasts=seen*192, visibility_states=seen*193,
                candidate_predictions=4*192*24, held_combinations=evaluations,
                final_answers_per_order=evaluations*221184, passed=success)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("setup", "run"))
    for name in ("spec", "base", "selectors", "reference", "history", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    record = json.loads((args.out/f"{args.stage}.json").read_text())
    require(record["code_sha256"] == r.digest(Path(__file__).with_name("selector_online.py")), "runner")
    require(record["spec_sha256"] == r.digest(args.spec), "specification")
    require(spec["plan_sha256"] == r.digest(args.spec.with_suffix(".md")), "plan")
    for field, source in (("history", args.history), ("reference", args.reference), ("selectors", args.selectors),
                          ("weights", args.base), ("modules", Path(__file__).parent)):
        for filename, digest in spec[field].items():
            require(r.digest(source/filename) == digest, "changed source "+filename)
    begin = time.process_time()
    audit = setup(args, spec) if args.stage == "setup" else run(args, spec)
    audit.update(cpu_seconds=time.process_time()-begin, verifier=r.digest(Path(__file__)))
    dest = args.out/f"{args.stage}_verified.json"
    if dest.exists():
        old = json.loads(dest.read_text())
        require(all(old[k] == audit[k] for k in audit if k != "cpu_seconds"), "audit changed")
    else:
        dest.write_text(json.dumps(audit, indent=2)+"\n")
    print(audit)
