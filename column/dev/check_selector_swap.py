"""C119. Independent reconstruction of changed addresses and their available feedback."""
import argparse
import itertools
import json
from pathlib import Path
import time

import numpy as np

import check_cue_endpoints as c
import check_recursive_reuse as q
from check_release_selector import ORIGINS
from check_patch_logic import PAIRS, require, load

STEPS = [0, 1, 24, 48, 120, 192, 240, 360, 480]
ARMS = ("Frozen", "Standard", "Small", "Restart")
exchange = [1, 0, 2, 3]
permutations = list(itertools.permutations(range(4)))
pair_indices = {ordered: i//2 for i, ordered in enumerate(c.ROUTES)}
equal = np.testing.assert_array_equal


def shifted(key):
    """Determine which real tile now occupies each old input slot."""
    by_symbol = c.DESTINATION[key-200]
    moved = np.array([exchange[corner] for corner in by_symbol])
    return [by_symbol.index(corner) for corner in moved]


def edited(bank, key):
    return [(*data[:4], data[4][:, shifted(key)]) for data in bank]


def remap(weights, mapping):
    result = weights.copy()
    for layer in ("cue.out.weight", "cue.out.bias"):
        inverse = [list(mapping).index(i) for i in range(4)]
        result[layer] = weights[layer][inverse]
    return result


def schedule(seed, rounds):
    rng = np.random.Generator(np.random.PCG64(seed))
    original = [(i, j) for i in range(6) for j in range(6) if q.family(i, j) == "practiced"]
    return np.asarray([original[k] for _ in range(rounds) for k in rng.permutation(24)])


def rebuild(args, spec, dest, seed, key, pilot):
    result = {}
    for name, n, parity in (("train", 240, 0), ("held", 24, 1), ("extension", 288, 0)):
        if name == "extension" and pilot:
            continue
        base = seed+300*(name == "extension")
        active = slice(None)
        if name == "train" and pilot:
            active = slice(48, 72)
            samples = []
            for side, offset in zip("AB", (10000, 20000)):
                src = c.regenerate(base+offset, base+offset+20000, 240, 0, True)
                samples.append(c.rebuild({k: v[active] for k, v in src.items()}, load(dest/f"train_{side}.npz")))
        else:
            samples = q.independent_data(dest, name, base, parity, n, parity == 0)
        if name != "extension":
            stored = load(dest/f"{name}_bank.npz")
            for k, old in load(args.reference/str(seed)/f"{name}_bank.npz").items():
                q.close(stored[k], old[active])
        result[name] = q.read_lower(args, spec, samples, dest, name, key, "Contrast")
    original = schedule(seed, 10)
    equal(original, np.load(args.reference/str(seed)/"schedule.npy"))
    if pilot:
        calls = original[48:72]
    else:
        calls = np.concatenate([original, schedule(seed+300, 12)])
    equal(calls, np.load(dest/"schedule.npy"))
    return result, calls


def old_weights(args, seed):
    saved = load(args.reference/str(seed)/"Standard"/"Delayed_history.npz")
    return q.weights(saved, 48)


def logits_for_request(bank, router, key, i, pair):
    raw = []
    for side in range(2):
        evidence, _ = c.route(key-200, router, bank[side][4][i:i+1])
        raw.append(evidence[0, 2*pair[side]])
    return np.stack(raw)


def pairs(raw):
    return np.stack([raw[:, 0, i]+raw[:, 1, j] for i, j in c.ROUTES], axis=1)


def gradient(raw, classes, target):
    """Integrate one route out first and differentiate each endpoint marginal."""
    w = q.probability(pairs(raw))
    likelihood = q.probability(classes)[:, :, np.arange(256), target]
    joint = likelihood.repeat(2, 0).repeat(2, 1)
    grad = np.empty_like(raw)
    for role in (0, 1):
        conditional = np.einsum("i,ijx->jx", w[1-role], joint if role else joint.swapaxes(0, 1))
        marginal = w[role] @ conditional
        dr = w[role]*(1-(conditional/marginal).mean(1))
        for position in (0, 1):
            for corner in range(4):
                grad[role, position, corner] = sum(dr[j] for j, route in enumerate(c.ROUTES)
                                                   if route[position] == corner)
    return grad


def rekey(bank, key, upper, router, calls, dest):
    raw = load(dest/"Rekey_diagnostic.npz")
    equal(raw["candidates"], permutations)
    lhs, rhs = q.paired_labels(bank)
    costs = np.zeros(24, dtype=int)
    active = 0
    resolve = None
    known = permutations.index(tuple(exchange))
    slopes, mistakes = [], []
    for step, pair in enumerate(calls):
        logits = q.logits(upper, bank[0][0][step:step+1], bank[1][0][step:step+1])[0]
        symbols = logits_for_request(bank, router, key, step, pair)
        ordered = [c.ROUTES[i] for i in pairs(symbols).argmax(-1)]
        y = q.three_way(lhs[step, pair[0]], rhs[step, pair[1]])

        def errors(mapping):
            left, right = [pair_indices[(mapping[a], mapping[b])] for a, b in ordered]
            return int((logits[left, right].argmax(-1) != y).sum())

        equal(raw["choice"][step], active)
        before = errors(permutations[active])
        mistakes.append(before)
        equal(raw["before"][step], [step, *pair, active, before])
        if step < 24:
            error = [errors(mapping) for mapping in permutations]
            equal(raw["errors"][step], error)
            costs += error
            if (costs == 0).sum() == 1 and resolve is None:
                active = int(np.argmin(costs))
                resolve = step+1
            q.close(raw["scores"][step], symbols)
            derivative = gradient(symbols, logits, y)
            q.close(raw["gradient"][step], derivative)
            q.close(raw["analytic"][step], derivative)
            for i, j in enumerate(pair):
                for pos, requested in enumerate(PAIRS[j]):
                    if requested < 2:
                        g = derivative[i, pos]
                        slopes.append([step, i, j, requested, g[1-requested]-g[requested]])
    q.close(raw["slopes"], slopes)
    equal(raw["choice"][-1], active)
    require(active == known and resolve is not None and costs[known] == 0, "wrong inferred permutation")
    require((raw["choice"][resolve:] == active).all(), "key was not locked")
    return raw, dict(locked=resolve, permutation=exchange, key_errors=0,
                     runner_up=int(np.partition(costs, 1)[1]), pre_errors=sum(mistakes),
                     derivative_gap=float(abs(raw["analytic"]-raw["gradient"]).max()))


def examine(saved, key, test, upper, router, shifted_input=True):
    if shifted_input:
        saved = dict(saved, addresses=saved["addresses"][:, :, shifted(key)])
    return q.examine(saved, key, test, upper, router, False)


def setup(args, spec):
    raw = json.loads((args.out/"evidence.json").read_text())
    require(raw["spec_sha256"] == q.digest(args.spec), "spec")
    checks = {(v["metric"], v["group"]): (v["value"], v["count"]) for v in raw["observations"]}
    total = len(checks)
    require(total == len(raw["observations"]), "duplicate gate")

    def compare(metric, group, value, n):
        actual, count = checks.pop((metric, group))
        q.close(actual, value)
        require(n == count, f"denominator {metric}")

    for seed, key in ORIGINS.items():
        parent = args.out/f"pilot_{seed}"
        banks, calls = rebuild(args, spec, parent, seed, key, True)
        upper, router = old_weights(args, seed)
        vote, info = rekey(edited(banks["train"], key), key, upper, router, calls, parent)
        for role, side in enumerate("AB"):
            g = f"{seed} {side}"
            for label, name in (("practice", "train"), ("held", "held")):
                messages, hits, bits, labels, tiles = banks[name][role]
                scores, addresses = c.route(key-200, router, tiles)
                correct = np.repeat((messages > 0) == labels, 2, -1)
                compare("worst marker", g+" "+label, hits.mean((0, 1)).min(), 384)
                compare("worst comparison", g+" "+label, np.min(c.minimum_groups(correct, bits))/96, 96)
                compare("worst symbol", g+" "+label, addresses.mean(0).min(), 24)
                choices = c.choices(scores[:, ::2])
                compare("worst ordered route", g+" "+label, (choices == np.arange(0, 12, 2)).mean(0).min(), 24)
            requests = calls[:, role]
            compare("minimum practice requests", g, np.bincount(requests, minlength=6).min(), 6)
            answers = banks["train"][role][3]
            changes = []
            for n, request in enumerate(requests):
                i, j = PAIRS[request]
                old = pair_indices[exchange[i], exchange[j]]
                amount = (answers[n, :, request] != answers[n, :, old]).sum()
                require(amount == (8 if request > 1 else 0), "feedback signal mismatch")
                changes.append(amount)
            compare("informative endpoints", g, int((requests >= 2).sum()), 24)
            compare("new lower labels", g, sum(changes), 256)
            compare("horizontal changes", g, sum(k for k, r in zip(changes, requests) if r < 2), 128)
        learned = permutations[int(vote["choice"][-1])]
        for label, mapping in (("original", range(4)), ("old", range(4)), ("known", exchange), ("learned", learned)):
            saved = load(parent/f"{label}.npz")
            shifted_input = label != "original"
            held = edited(banks["held"], key) if shifted_input else banks["held"]
            stats, _, _, path, hits = examine(saved, key, held, upper, remap(router, mapping), shifted_input)
            for role, side in enumerate("AB"):
                g = f"{seed} {side}"
                if label == "old":
                    moving = np.array(c.DESTINATION[key-200]) < 2
                    compare("shifted addresses", g, hits[role][:, moving].sum(), 48)
                    compare("untouched addresses", g, hits[role][:, ~moving].sum(), 48)
                    compare("ordered requests", g, stats["ordered"][role], 144)
                    compare("unordered requests", g, stats["unordered"][role], 144)
                    compare("top reversals", g, (path[role][:, 0] == 1).sum(), 24)
                    compare("bottom correct", g, (path[role][:, 1] == 2).sum(), 24)
                if label == "learned":
                    compare("resolved addresses", g, hits[role].sum(), 96)
                    compare("resolved routes", g, stats["ordered"][role], 144)
            for split in ("withheld", "practiced"):
                g = f"{seed} {split}"
                record = stats[split]
                if label == "old":
                    compare("old answers", g, record["right"], record["total"])
                    continue
                compare(label+" minimum", g, record["worst"], 1536)
                compare(label+" reversed roles", g, record["swap_right"], record["total"])
                weakest = min(record[k][j] for k in "AB" for j in ("changed", "stable"))
                compare(label+" weakest complement", g, weakest, record["total"]//2)
        for metric, value, n in (("candidate count", len(permutations), 24), ("true map errors", 0, 6144),
                                 ("runner-up errors", info["runner_up"], 6144),
                                 ("first unique step", info["locked"], 24),
                                 ("gradient discrepancy", info["derivative_gap"], 384)):
            compare(metric, str(seed), value, n)
        print(seed, "verified", info)
    require(not checks, "unexpected gates")
    return dict(observations=total, held_predictions=4*4*221184, swapped_predictions=4*4*221184,
                diagnostic_gradients=4*384, candidate_answers=4*24*24*256)


def join(left, right, key):
    result = []
    for role in (0, 1):
        result.append(tuple(np.concatenate([a[48:], b]) for a, b in zip(left[role], right[role])))
    return edited(result, key)


def history_audit(args, spec, seed, key, arm, dest, bank, calls, record):
    history = load(dest/f"{arm}_history.npz")
    warm = load(dest/f"{arm}_warmup.npz")
    prior = args.reference/str(seed)/"Standard"
    previous = load(prior/"Delayed_history.npz")
    equal(warm.pop("pre"), np.load(prior/"Delayed_pre.npy")[:48])
    equal(warm.pop("clocks"), np.load(prior/"Delayed_clocks.npy")[:49])
    require(warm.keys() == history.keys() == previous.keys(), "unexpected state names")
    restart = q.selector(args, spec, key, "Contrast", 0)
    norms = np.zeros(481)
    changed = np.zeros(480, dtype=bool)
    for name, value in history.items():
        equal(warm[name], previous[name][:49])
        require(len(value) == 481 and np.isfinite(value).all(), "history length")
        if name.startswith("router."):
            equal(value[0], restart[name[7:]] if arm == "Restart" else warm[name][48])
            delta = value.reshape(481, -1)
            changed |= (delta[:-1] != delta[1:]).any(1)
            norms += ((delta-delta[0])**2).sum(1)
        else:
            equal(value[0], warm[name][48])
    ticks = np.load(dest/f"{arm}_clocks.npy")
    equal(ticks[:, 0], 48+np.arange(481))
    equal(ticks[:, 1], np.arange(481)*(arm != "Frozen"))
    equal(ticks[:, 2], 953+967*(ticks[:, 1] > 0))
    if arm == "Frozen":
        require(not changed.any(), "frozen selector moved")
    equal([record["upper_updates"], record["selector_updates"], record["optimizer_scalars"]], ticks[-1])
    equal([record["changed"], record["changed_192"]], [changed.sum(), changed[:192].sum()])
    q.close([record["max_distance"], record["distance"]], np.sqrt([max(norms), norms[-1]]))
    pre = np.load(dest/f"{arm}_pre.npy")
    for first in (0, 240):
        chunk = slice(first, first+240)
        subset = [tuple(k[chunk] for k in side) for side in bank]
        partial = pre[chunk].copy()
        partial[:, 0] -= first
        q.prequential(subset, calls[chunk], {k: v[chunk] for k, v in history.items()}, key, partial, False)
    require(record["pre_errors"] == 480*256-pre[:, 5].sum(), "sample errors")
    require(record["pre_errors_192"] == 192*256-pre[:192, 5].sum(), "early errors")
    return history


def check_status(arm, record, key, held, dest, state):
    archive = load(dest/f"{arm}_routes.npz")
    symbols, ordered, unordered = [], [], []
    wrong = 0
    zeros, safe, ordered_ok = [], [], []
    for step in range(481):
        upper, router = state(step)
        symbol_hit, ordered_hit, unordered_hit = [], [], []
        for board in range(2):
            addresses, scores = q.route(key, router, held[board][4], False)
            expected = np.array(c.DESTINATION[key-200])
            actual = scores.argmax(-1)
            equal(archive["addresses"][step, :, board][:, shifted(key)], addresses)
            equal(archive["routes"][step, :, board], actual)
            symbol_hit.append(((addresses == expected).sum(0)[np.argsort(expected)]).tolist())
            ordered_hit.append((actual == np.arange(0, 12, 2)).sum(0).tolist())
            unordered_hit.append((actual//2 == np.arange(6)).sum(0).tolist())
        symbols.append(symbol_hit)
        ordered.append(ordered_hit)
        unordered.append(unordered_hit)
        zeros.append(all(a[0] == 24 and a[1] == 24 for a in symbol_hit))
        safe.append(all(a[2] == a[3] == r[1] == 24 for a, r in zip(symbol_hit, ordered_hit)))
        ordered_ok.append(all(sum(r) >= 143 for r in ordered_hit))
        if step in STEPS:
            pred = load(dest/f"{arm}_{step}.npz")
            equal(archive["addresses"][step], pred["addresses"])
            equal(archive["routes"][step], pred["routes"])
            result, misses, _, _, _ = examine(pred, key, held, upper, router)
            require(result == record["steps"][str(step)], f"held totals {arm} {step}")
            wrong += misses
    equal(record["symbols"], symbols)
    equal(record["ordered"], ordered)
    equal(record["unordered"], unordered)
    full = [a and b and c for a, b, c in zip(zeros, safe, ordered_ok)]
    for sequence, label in ((zeros, "first_changed_round"), (full, "first_full_round")):
        first = next((end for end in range(24, 481) if all(sequence[end-23:end+1])), None)
        require(first == record[label], "first acquisition window")
    for limit in (192, 480):
        final = record["steps"][str(limit)]
        end = np.asarray(symbols[limit])
        latest = slice(limit-23, limit+1)
        status = dict(acquired=all(zeros[latest]+ordered_ok[latest]) and final["passes"],
                      protected=all(safe[:limit+1]), affected_states=safe[:limit+1].count(False),
                      worst_bottom=int(np.min(np.array(symbols[:limit+1])[:, :, 2:])),
                      worst_bottom_pair=int(np.min(np.array(ordered[:limit+1])[:, :, 1])),
                      changed=int(end[:, :2].sum()), untouched=int(end[:, 2:].sum()),
                      ordered=sum(final["ordered"]), unordered=sum(final["unordered"]),
                      reversed_top=sum(unordered[limit][i][0]-ordered[limit][i][0] for i in (0, 1)),
                      lost_comparisons=288-sum(final["unordered"]))
        require(status == record[str(limit)], f"budget scores {arm} {limit}")
    return wrong


def run(args, spec):
    summary = json.loads((args.out/"summary.json").read_text())
    wrong = 0
    decision = {192: True, 480: True}
    for seed, key in ORIGINS.items():
        dest = args.out/str(seed)
        result = summary["results"][str(seed)]
        require(json.loads((dest/"summary.json").read_text()) == result, "per-start summary")
        data, requests = rebuild(args, spec, dest, seed, key, False)
        train = join(data["train"], data["extension"], key)
        held = edited(data["held"], key)
        calls = requests[48:]
        for block in calls.reshape(20, 24, 2):
            for role in (0, 1):
                equal(np.bincount(block[:, role]), np.full(6, 4))
        upper, router = old_weights(args, seed)
        raw, info = rekey(train, key, upper, router, calls, dest)
        info["pre_errors_192"] = int(raw["before"][:192, -1].sum())
        require(all(result["Rekey"][k] == v for k, v in info.items()), "Rekey diagnostics")
        wrong += check_status("Rekey", result["Rekey"], key, held, dest,
                              lambda n: (upper, remap(router, permutations[raw["choice"][n]])))
        print(seed, "Rekey verified")
        for arm in ARMS:
            history = history_audit(args, spec, seed, key, arm, dest, train, calls, result[arm])
            wrong += check_status(arm, result[arm], key, held, dest, lambda n: q.weights(history, n))
            print(seed, arm, "verified")
        for n in decision:
            k = str(n)
            movement = result["Small"]["changed" if n == 480 else "changed_192"]
            decision[n] &= bool(movement and result["Small"][k]["acquired"] and result["Small"][k]["protected"]
                                and result["Rekey"][k]["acquired"] and not result["Frozen"][k]["acquired"])
    require(all(summary["decisions"][str(k)] == v for k, v in decision.items()), "main decision")
    return dict(preupdate_records=20*480, addresses=20*481*192, routes=20*481*288,
                held_answers=20*9*221184, swapped_answers=20*9*221184, missing_marker_checks=wrong)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("setup", "run"))
    for key in ("base", "spec", "selectors", "reference", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    source = json.loads((args.out/f"{args.stage}.json").read_text())
    require(source["code_sha256"] == q.digest(Path(__file__).with_name("selector_swap.py")), "runner")
    require(source["spec_sha256"] == q.digest(args.spec), "specification")
    for name, wanted in spec["reference"].items():
        require(q.digest(args.reference/name) == wanted, "reference hash")
    start = time.process_time()
    report = setup(args, spec) if args.stage == "setup" else run(args, spec)
    report.update(cpu_seconds=time.process_time()-start, verifier=q.digest(Path(__file__)))
    print(report)
    target = args.out/f"{args.stage}_verified.json"
    if target.exists():
        old = json.loads(target.read_text())
        for k in report.keys()-{"cpu_seconds"}:
            require(old[k] == report[k], "audit changed")
    else:
        target.write_text(json.dumps(report, indent=2)+"\n")
