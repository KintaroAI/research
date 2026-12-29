"""C119. Two symbol meanings change after training the upper reader for 48 steps."""
import argparse
import itertools
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn

import cue_endpoints as c
import patch_logic as p
import recursive_reuse as r
import release_selector as t

ARMS = {"Frozen": None, "Standard": .005, "Small": .0005, "Restart": .005}
STEPS = (0, 1, 24, 48, 120, 192, 240, 360, 480)
BUDGETS = (192, 480)
UNCHANGED = np.arange(4)
CHANGE = np.array([1, 0, 2, 3])
PERMS = np.array(list(itertools.permutations(range(4))))
PAIR_ID = np.full((4, 4), -1, dtype=int)
for index, (a, b) in enumerate(p.PAIRS):
    PAIR_ID[a, b] = PAIR_ID[b, a] = index


def symbol_key(seed, switched=True):
    original = np.array(c.KEY[t.origin(seed)-200])
    return original[CHANGE] if switched else original


def switch(bank, seed):
    """Change pictured requests only. Desired marker pairs, markers and labels stay fixed."""
    return dict(bank, cues=bank["tiles"][:, :, symbol_key(seed)[np.array(p.PAIRS)]])


def select(bank, part):
    return {k: v[part] for k, v in bank.items()}


def combine(first, second):
    return {k: (torch.cat if torch.is_tensor(v) else np.concatenate)([v, second[k]]) for k, v in first.items()}


def extension(seed):
    rng = np.random.default_rng(seed+300)
    return np.vstack([rng.permutation(np.argwhere(~r.SAME)) for _ in range(12)])


def read_data(args, spec, dest, seed, pilot):
    key = t.origin(seed)
    lower = r.frozen(args, spec, key, t.KIND)
    result = {}
    sizes = [("held", 24), ("train", 240)]
    if not pilot:
        sizes.append(("extension", 288))
    for name, size in sizes:
        odd = name == "held"
        fields = r.make_source(seed+300*(name == "extension"), size, odd, train=not odd)
        active = slice(48, 72) if name == "train" and pilot else slice(None)
        fields = [{k: v[active] for k, v in side.items()} for side in fields]
        r.save_source(dest, name, fields)
        bank = r.prepare(lower, fields, key, t.KIND)
        r.save_bank(dest, name, bank)
        if name != "extension":
            with np.load(args.reference/str(seed)/f"{name}_bank.npz") as previous:
                for name0, values in previous.items():
                    np.testing.assert_allclose(bank[name0], values[active], atol=1e-11, rtol=1e-11)
        result[name] = bank
    r.same(lower, args.base/f"{key-300}_{t.KIND}_final.npz")
    return result


def warm(args, seed):
    key = t.origin(seed)
    router = r.selector(args, key, t.KIND, 512)
    upper = r.fresh(seed)
    src = args.reference/str(seed)/"Standard"/"Delayed_history.npz"
    with np.load(src) as previous:
        row = {k: v[48] for k, v in previous.items()}
    r.restore(upper, row, "upper")
    r.restore(router, row, "router")
    r.same(router, r.archive_path(args, key, t.KIND, 512))
    return upper, router


class Permuted(nn.Module):
    """Reassign the original selector's output columns to the candidate destinations."""
    def __init__(self, router, permutation):
        super().__init__()
        self.router = router
        self.inverse = np.argsort(permutation)

    def forward(self, tiles):
        return self.router(tiles)[..., self.inverse]


def predict(upper, router, bank, seed, switched=True):
    pred = r.predict(bank, router, upper)
    # C116 scores standalone tiles in their original symbol order. Present each
    # slot with the tile that now asks for that same corner. Keep raw predictions.
    original = symbol_key(seed, False)
    order = symbol_key(seed, switched)[np.argsort(original)]
    scoring = dict(pred, addresses=pred["addresses"][:, :, order])
    return pred, r.summarize(scoring, bank["labels"], t.origin(seed))


def present(bank, step, pair):
    i, j = pair
    cues = bank["cues"][step, [0, 1], [i, j]]
    bits = bank["labels"][step]
    target = torch.tensor((1+bits[0, :, i, None]-bits[1, None, :, j]).reshape(256), dtype=torch.long)
    return cues, target


def ordered_gradient(raw, logits, labels):
    """Exact posterior over all 12 × 12 route orders. Average prior minus posterior."""
    prior = c.pair_scores(raw).softmax(-1).numpy()
    joint = prior[0, :, None]*prior[1, None, :]
    probs = logits[0].softmax(-1).numpy()
    likelihood = probs[np.arange(len(labels)), :, :, labels.numpy()]
    posterior = likelihood.repeat(2, 1).repeat(2, 2)*joint
    posterior /= posterior.sum((1, 2), keepdims=True)
    avg = posterior.mean(0)
    route_grad = prior-np.stack((avg.sum(1), avg.sum(0)))
    return np.einsum("bi,iqk->bqk", route_grad, np.eye(4)[c.ORDERS])


def permutation_errors(raw, classes, target, candidates):
    """Only original outputs and final labels determine a candidate's error count."""
    original = c.ORDERS[c.pair_scores(raw).argmax(-1).numpy()]
    after = candidates[:, original]
    pairs = PAIR_ID[after[:, :, 0], after[:, :, 1]]
    selected = classes[:, pairs[:, 0], pairs[:, 1]]
    return (selected != target[:, None]).sum(0)


def rekey(upper, router, bank, calls, dest):
    start = time.process_time()
    totals = np.zeros(24, dtype=int)
    guesses = [0]
    locked = None
    rows, costs, gradients, analytic, outputs, slopes = [], [], [], [], [], []
    for step, pair in enumerate(calls):
        cues, target = present(bank, step, pair)
        with torch.no_grad():
            raw = router(cues)
            logits = r.upper_logits(upper, bank["values"][step:step+1])
            classes = logits[0].argmax(-1).numpy()
        chosen = guesses[-1]
        candidates = PERMS if step < 24 else PERMS[[chosen]]
        errors = permutation_errors(raw, classes, target.numpy(), candidates)
        before = int(errors[chosen] if step < 24 else errors[0])
        rows.append((step, *pair, chosen, before))
        if step < 24:
            costs.append(errors)
            totals += errors
            if locked is None and (totals == 0).sum() == 1:
                locked = step+1
                chosen = int(np.argmin(totals))
            # The derivative is for diagnostics only. Never update either learned cell here.
            reference = ordered_gradient(raw, logits, target)
            outputs.append(raw.numpy().copy())
            analytic.append(reference)
            scores = raw.detach().requires_grad_(True)
            loss = nn.functional.nll_loss(r.mixture(c.pair_scores(scores), logits).reshape(256, 3), target)
            grad = torch.autograd.grad(loss, scores)[0].numpy()
            gradients.append(grad)
            for board, wanted in enumerate(pair):
                for position, corner in enumerate(p.PAIRS[wanted]):
                    if corner < 2:
                        g = grad[board, position]
                        slopes.append((step, board, int(wanted), corner, g[CHANGE[corner]]-g[corner]))
        guesses.append(chosen)
    seconds = time.process_time()-start
    if locked is None:
        raise ValueError("feedback failed to identify a unique key")
    np.savez(dest/"Rekey_diagnostic.npz", candidates=PERMS, errors=costs, before=rows, choice=guesses,
             gradient=gradients, analytic=analytic, scores=outputs, slopes=slopes)
    return np.asarray(guesses), dict(locked=locked, permutation=PERMS[guesses[-1]].tolist(),
                key_errors=int(totals[np.nonzero((PERMS == CHANGE).all(1))[0][0]]),
                runner_up=int(np.sort(totals)[1]), derivative_gap=float(abs(np.array(gradients)-analytic).max()),
                pre_errors=sum(row[4] for row in rows), fit_cpu=seconds)


def setup(args, spec):
    observations = []

    def add(metric, group, value, count):
        observations.append(dict(metric=metric, group=group, value=float(value), count=int(count)))

    for seed in t.SEEDS:
        dest = args.out/f"pilot_{seed}"
        dest.mkdir()
        data = read_data(args, spec, dest, seed, True)
        upper, router = warm(args, seed)
        calls = r.schedule(seed)[48:72]
        np.save(dest/"schedule.npy", calls)
        practice = switch(data["train"], seed)
        held = switch(data["held"], seed)
        choices, info = rekey(upper, router, practice, calls, dest)
        learned = PERMS[choices[-1]]
        for side, role in enumerate("AB"):
            g = f"{seed} {role}"
            for name, fields in (("practice", data["train"]), ("held", data["held"])):
                group = g+" "+name
                with torch.no_grad():
                    addresses = router(fields["tiles"][:, side]).argmax(-1).numpy()
                    paths = c.pair_scores(router(fields["cues"][:, side])).argmax(-1).numpy()
                hit = fields["markers"][:, side].sum((0, 1))
                add("worst marker", group, hit.min()/384, 384)
                good = (fields["values"][:, side].numpy() > 0) == fields["labels"][:, side]
                add("worst comparison", group, np.min(c.ordered_groups(np.repeat(good, 2, -1)))/96, 96)
                ok = addresses == np.argsort(symbol_key(seed, False))
                add("worst symbol", group, ok.sum(0).min()/24, 24)
                add("worst ordered route", group, (paths == np.arange(0, 12, 2)).sum(0).min()/24, 24)
            request = calls[:, side]
            add("minimum practice requests", g, np.bincount(request, minlength=6).min(), 6)
            positions = np.array(p.PAIRS)[request]
            damaged = PAIR_ID[CHANGE[positions[:, 0]], CHANGE[positions[:, 1]]]
            bits = practice["labels"][:, side]
            changes = (bits[np.arange(24), :, request] != bits[np.arange(24), :, damaged]).sum(1)
            informative = request >= 2
            if (changes[informative] != 8).any():
                raise ValueError("missing informative question")
            add("informative endpoints", g, informative.sum(), 24)
            add("new lower labels", g, changes[informative].sum(), 256)
            add("horizontal changes", g, changes[~informative].sum(), 128)
        for label, model, bank in (("original", router, data["held"]), ("old", router, held),
                                    ("known", Permuted(router, CHANGE), held),
                                    ("learned", Permuted(router, learned), held)):
            pred, stats = predict(upper, model, bank, seed, label != "original")
            np.savez(dest/f"{label}.npz", **pred)
            for index, side in enumerate("AB"):
                g = f"{seed} {side}"
                if label == "old":
                    right = pred["addresses"][:, index, symbol_key(seed)] == np.arange(4)
                    add("shifted addresses", g, right[:, :2].sum(), 48)
                    add("untouched addresses", g, right[:, 2:].sum(), 48)
                    add("ordered requests", g, stats["ordered"][index], 144)
                    add("unordered requests", g, stats["unordered"][index], 144)
                    add("top reversals", g, (pred["routes"][:, index, 0] == 1).sum(), 24)
                    add("bottom correct", g, (pred["routes"][:, index, 1] == 2).sum(), 24)
                if label == "learned":
                    add("resolved addresses", g, stats["addresses"][index], 96)
                    add("resolved routes", g, stats["ordered"][index], 144)
            for split in r.GROUPS:
                g = f"{seed} {split}"
                s = stats[split]
                if label == "old":
                    add("old answers", g, s["right"], s["total"])
                else:
                    add(label+" minimum", g, s["worst"], 1536)
                    add(label+" reversed roles", g, s["swap_right"], s["total"])
                    weak = min(s[side][k] for side in "AB" for k in ("changed", "stable"))
                    add(label+" weakest complement", g, weak, s["total"]//2)
        for metric, value, count in (("candidate count", len(PERMS), 24),
                                      ("true map errors", info["key_errors"], 6144),
                                      ("runner-up errors", info["runner_up"], 6144),
                                      ("first unique step", info["locked"], 24),
                                      ("gradient discrepancy", info["derivative_gap"], 384)):
            add(metric, str(seed), value, count)
        print("setup", seed, info)
    p.save_json(args.out/"evidence.json", dict(spec_sha256=c.digest(args.spec), observations=observations))


def learn(args, seed, arm, dest, initial, bank, calls):
    """Replay the 48 warmup steps exactly, then change the symbol meanings."""
    begin = time.process_time()
    key = t.origin(seed)
    upper, router = r.fresh(seed), r.selector(args, key, t.KIND, 512)
    optimizer = torch.optim.Adam([{"params": upper.parameters(), "lr": .005},
                                  {"params": router.parameters(), "lr": ARMS[arm] or .005}])
    ref = args.reference/str(seed)/"Standard"
    with np.load(ref/"Delayed_history.npz") as saved:
        first = {k: v[:49] for k, v in saved.items()}
    initial_records = np.load(ref/"Delayed_pre.npy")[:48]
    initial_clocks = np.load(ref/"Delayed_clocks.npy")[:49]
    records, history, clocks = [], [], []
    before, warm_records, warm_clocks = [], [], []
    for step in range(-48, 481):
        row = t.snapshot(upper, router)
        count = sum(v.numel() for state in optimizer.state.values() for v in state.values())
        current = (t.clock(optimizer, upper), t.clock(optimizer, router), count)
        if step <= 0:
            before.append(row)
            warm_clocks.append(current)
            for name, value in row.items():
                if not np.array_equal(first[name][48+step], value):
                    raise ValueError("warmup mismatch")
            if not np.array_equal(initial_clocks[48+step], current):
                raise ValueError("warmup clock")
        if step == 0 and arm == "Restart":
            router.load_state_dict(r.selector(args, key, t.KIND, 0).state_dict())
            row = t.snapshot(upper, router)
        if step >= 0:
            history.append(row)
            clocks.append(current)
        if step == 480:
            break
        router.requires_grad_(step >= 0 and ARMS[arm] is not None)
        source, index = (initial, step+48) if step < 0 else (bank, step)
        pair = calls[step+48]
        if r.SAME[tuple(pair)]:
            raise ValueError("withheld crossing")
        pictures, target = present(source, index, pair)
        optimizer.zero_grad(set_to_none=True)
        scores = c.pair_scores(router(pictures))
        logits = r.upper_logits(upper, source["values"][index:index+1])
        loss = nn.functional.nll_loss(r.mixture(scores, logits).reshape(256, 3), target)
        with torch.no_grad():
            a, b = scores.argmax(-1)
            guess = logits[0, :, a//2, b//2].argmax(-1)
            record = (index, *pair, int(a), int(b), int((guess == target).sum()), loss.item())
            if step < 0:
                warm_records.append(record)
                np.testing.assert_array_equal(initial_records[index], record)
            else:
                records.append(record)
        loss.backward()
        optimizer.step()
    seconds = time.process_time()-begin
    weights = {k: np.stack([item[k] for item in history]) for k in history[0]}
    np.savez(dest/f"{arm}_warmup.npz", clocks=warm_clocks, pre=warm_records,
             **{k: np.stack([s[k] for s in before]) for k in before[0]})
    np.savez(dest/f"{arm}_history.npz", **weights)
    np.save(dest/f"{arm}_pre.npy", records)
    np.save(dest/f"{arm}_clocks.npy", clocks)
    changed, distance = t.movement(weights)
    return weights, dict(fit_cpu=seconds, upper_updates=clocks[-1][0], selector_updates=clocks[-1][1],
                         optimizer_scalars=clocks[-1][2], changed=int(changed.sum()),
                         changed_192=int(changed[:192].sum()), max_distance=float(distance.max()),
                         distance=float(distance[-1]), pre_errors=480*256-sum(row[5] for row in records),
                         pre_errors_192=192*256-sum(row[5] for row in records[:192]))


@torch.no_grad()
def tile_choices(router, tiles, seed):
    scores = router(tiles)
    by_request = scores[:, :, symbol_key(seed)[np.array(p.PAIRS)]]
    return scores.argmax(-1).numpy(), c.pair_scores(by_request).argmax(-1).numpy()


def evaluate(args, dest, seed, arm, held, weights=None, keys=None):
    """Cache the two distinct Rekey states. Neural fits have 481 potentially distinct states."""
    upper, router = warm(args, seed)
    steps, cache = {}, {}
    addresses, choices = [], []
    for index in range(481):
        if keys is not None:
            choice = int(keys[index])
            if choice not in cache:
                model = Permuted(router, PERMS[choice])
                cache[choice] = (tile_choices(model, held["tiles"], seed), predict(upper, model, held, seed))
            selected, outputs = cache[choice]
        else:
            row = {k: v[index] for k, v in weights.items()}
            r.restore(router, row, "router")
            selected = tile_choices(router, held["tiles"], seed)
            if index in STEPS:
                r.restore(upper, row, "upper")
                outputs = predict(upper, router, held, seed)
        addresses.append(selected[0])
        choices.append(selected[1])
        if index in STEPS:
            pred, steps[index] = outputs
            np.testing.assert_array_equal(pred["addresses"], selected[0])
            np.testing.assert_array_equal(pred["routes"], selected[1])
            np.savez(dest/f"{arm}_{index}.npz", **pred)
    addresses, choices = np.stack(addresses), np.stack(choices)
    np.savez(dest/f"{arm}_routes.npz", addresses=addresses, routes=choices)
    return steps, addresses, choices


def summarize(seed, steps, addresses, choices):
    symbols = (addresses[..., symbol_key(seed)] == np.arange(4)).sum(1)
    ordered = (choices == np.arange(0, 12, 2)).sum(1)
    unordered = (choices//2 == np.arange(6)).sum(1)
    altered = (symbols[:, :, :2] >= .99*24).all((1, 2))
    safe = (symbols[:, :, 2:] >= .99*24).all((1, 2)) & (ordered[:, :, 1] >= .99*24).all(1)
    routes = (ordered.sum(2) >= .99*144).all(1)

    def first_round(values):
        ends = np.nonzero(np.convolve(values[1:].astype(int), np.ones(24), mode="valid") == 24)[0]
        return int(ends[0]+24) if len(ends) else None

    report = dict(first_changed_round=first_round(altered), first_full_round=first_round(altered & safe & routes),
                  symbols=symbols.tolist(), ordered=ordered.tolist(), unordered=unordered.tolist())
    for limit in BUDGETS:
        last = slice(limit-23, limit+1)
        to_date = slice(0, limit+1)
        acquired = (altered[last] & routes[last]).all() and steps[limit]["passes"]
        report[str(limit)] = dict(acquired=bool(acquired), protected=bool(safe[to_date].all()),
                affected_states=int((~safe[to_date]).sum()),
                worst_bottom=int(symbols[to_date, :, 2:].min()), worst_bottom_pair=int(ordered[to_date, :, 1].min()),
                changed=int(symbols[limit, :, :2].sum()), untouched=int(symbols[limit, :, 2:].sum()),
                ordered=int(ordered[limit].sum()), unordered=int(unordered[limit].sum()),
                reversed_top=int(unordered[limit, :, 0].sum()-ordered[limit, :, 0].sum()),
                lost_comparisons=int(288-unordered[limit].sum()))
    return report


def run(args, spec):
    start_cpu, start_wall = time.process_time(), time.monotonic()
    results = {}
    for seed in t.SEEDS:
        dest = args.out/str(seed)
        dest.mkdir()
        banks = read_data(args, spec, dest, seed, False)
        base = select(banks["train"], slice(0, 48))
        after = combine(select(banks["train"], slice(48, None)), banks["extension"])
        train = switch(after, seed)
        test = switch(banks["held"], seed)
        calls = np.vstack((r.schedule(seed), extension(seed)))
        np.save(dest/"schedule.npy", calls)
        keys, info = rekey(*warm(args, seed), train, calls[48:], dest)
        samples = np.load(dest/"Rekey_diagnostic.npz")["before"]
        info["pre_errors_192"] = int(samples[:192, -1].sum())
        steps, addr, routes = evaluate(args, dest, seed, "Rekey", test, keys=keys)
        if not steps[480]["passes"] or info["permutation"] != CHANGE.tolist():
            raise ValueError("Rekey control failed")
        result = dict(Rekey=dict(**info, steps=steps, **summarize(seed, steps, addr, routes)))
        print(seed, "Rekey", info)
        for arm in ARMS:
            history, costs = learn(args, seed, arm, dest, base, train, calls)
            steps, addr, routes = evaluate(args, dest, seed, arm, test, weights=history)
            result[arm] = dict(**costs, steps=steps, **summarize(seed, steps, addr, routes))
            print(seed, arm, "active steps", costs["changed"], result[arm]["192"], result[arm]["480"])
        results[seed] = result
        p.save_json(dest/"summary.json", result)
    decisions = {}
    for budget in ("192", "480"):
        any_changes = "changed_192" if budget == "192" else "changed"
        decisions[budget] = all(row["Small"][any_changes] > 0 and row["Small"][budget]["acquired"]
              and row["Small"][budget]["protected"] and not row["Frozen"][budget]["acquired"]
              and row["Rekey"][budget]["acquired"] for row in results.values())
    p.save_json(args.out/"summary.json", dict(results=results, decisions=decisions,
                cpu_seconds=time.process_time()-start_cpu, wall_seconds=time.monotonic()-start_wall))
    print("decisions", decisions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("setup", "run"))
    for key in ("base", "spec", "selectors", "reference", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    signal.alarm(1600)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec = json.loads(args.spec.read_text())
    r.validate(args, spec)
    for name, expected in spec["reference"].items():
        if c.digest(args.reference/name) != expected:
            raise ValueError("C118 reference changed")
    info = dict(command=[sys.executable, *sys.argv], python=sys.version, torch=torch.__version__,
                numpy=np.__version__, device="cpu", threads=torch.get_num_threads(),
                revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                code_sha256=c.digest(__file__), spec_sha256=c.digest(args.spec))
    if args.stage == "setup":
        args.out.mkdir(exist_ok=False, parents=True)
    else:
        before = json.loads((args.out/"setup.json").read_text())
        if any(info[k] != before[k] for k in info if k not in ("command", "revision")):
            raise RuntimeError("configuration changed")
        if not (args.out/"setup_verified.json").is_file():
            raise RuntimeError("verify setup first")
    with (args.out/(args.stage+".json")).open("x") as handle:
        json.dump(info, handle, indent=2)
    if args.stage == "setup":
        setup(args, spec)
    else:
        run(args, spec)
