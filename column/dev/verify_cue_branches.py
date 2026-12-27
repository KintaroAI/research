"""Rebuild c/00022 from the random draws with direct, unordered counts per patch."""

from collections import Counter, defaultdict
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
from random import Random
import sys


PAIRS = list(combinations(range(9), 2))
MODES = ("real", "shuffled")
FILTERS = ("constant", "activity")


def check(value, message):
    if not value:
        raise ValueError(message)


def label(bits, order, hidden):
    if order == "AB":
        return bits[1]*bits[4]
    return 1-(bits[-2]*bits[-1] if hidden else bits[3]*bits[7])


def draws(seed, position, order, hidden, scenes):
    gen = Random("22-scenes-{}-{}".format(seed, position))
    check(len(scenes) == 768, "Block size")
    rows = []
    for s in scenes:
        gap, phase, *bits = map(int, s)
        check(gap == gen.randrange(7) and phase == gen.randrange(2), "Context or drive")
        high = 7 if phase else 1
        check(len(bits) == 11 and all(v == int(gen.randrange(8) < high) for v in bits), "Scene bits")
        rows.append((bits[:9], label(bits, order, hidden)))
    return rows


def margin(counts):
    return counts[1] - counts[0]


def majority(counts, default):
    return int(counts[1] > counts[0]) if counts[0] != counts[1] else default


def patch_and_drive(x, pair):
    a, b = pair
    patch = (x[a], x[b])
    rest = [v for i, v in enumerate(x) if i != a and i != b]
    return patch, sorted(rest)[3]


def recount(rows, pair):
    """Build prototypes in encounter order, independent of the original sender."""
    votes, drive, total = defaultdict(Counter), [Counter(), Counter()], Counter()
    feedback = []
    for i, (x, y) in enumerate(rows[:640]):
        patch, bg = patch_and_drive(x, pair)
        guess = majority(votes[patch], majority(total, 0))
        feedback.append(str(int(guess == y)))
        if i < 512:
            votes[patch][y] += 1
            drive[bg][y] += 1
            total[y] += 1
    lookup = {u: majority(v, majority(total, 0)) for u, v in votes.items()}
    check(len(lookup) == 4, "Four distinct patches")
    model = dict(pair=list(pair), symbols=[list(votes).index(u) for u in sorted(votes)],
                 votes=list(map(margin, votes.values())), bg=list(map(margin, drive)),
                 pooled=margin(total), fallback=majority(total, 0),
                 background=[majority(v, majority(total, 0)) for v in drive], table=list(lookup.values()))
    saved = dict(model, fit="".join(feedback[:512]), rank="".join(feedback[512:]))
    return model, saved, lookup


def validate(rows, model, lookup):
    bits = defaultdict(str)
    for x, y in rows[640:]:
        u, bg = patch_and_drive(x, model["pair"])
        for key, pred in (("pair", lookup[u]), ("constant", model["fallback"]),
                          ("activity", model["background"][bg])):
            bits[key] += "1" if pred == y else "0"
    wins = {k: v.count("1") for k, v in bits.items()}
    accept = wins["pair"] >= wins["constant"]+4
    keep = dict(constant=accept, activity=accept and wins["pair"] >= wins["activity"]+4)
    return dict(bits), wins, keep


def inspect_bank(trace, summary, seed, position, order, hidden):
    rows = draws(seed, position, order, hidden, trace["scenes"])
    expected = [recount(rows, pair) for pair in PAIRS]
    check([e[1] for e in expected] == trace["candidates"], "Fit, rank, symbols or votes")
    scores = [r["rank"].count("1") for _, r, _ in expected]
    check(scores == summary["scores"], "Rank counts")
    perm = list(range(36))
    Random(f"22-credit-{seed}-{position}").shuffle(perm)
    check(perm == trace["shuffled"] == summary["shuffled"], "Credit assignment")
    decisions = {}
    for credit in MODES:
        assignment = perm if credit == "shuffled" else range(36)
        ties = [a for a, b in enumerate(assignment) if scores[b] == max(scores)]
        model, _, lookup = expected[min(ties)]
        feedback, wins, keep = validate(rows, model, lookup)
        check(trace["validation"][credit] == feedback, "Validation signals")
        row = dict(model=model, tied=ties, credit=max(scores), wins=wins, keep=keep)
        check(row == summary["selected"][credit], "Ties, proposal or commitment")
        decisions[credit] = model, lookup, keep
    return decisions


def exhaust(learned, task, hidden, swap):
    branch = learned[task[::-1] if swap else task]
    targets = []
    calls = {(c, g): [] for c in MODES for g in FILTERS}
    for i in range(2048):
        bits = list(map(int, f"{i:011b}"))
        targets.append(label(bits, task, hidden))
        for c, (model, lookup, keep) in branch.items():
            patch = tuple(bits[j] for j in model["pair"])
            for g in FILTERS:
                value = lookup[patch] if keep[g] else model["fallback"]
                calls[c, g].append(str(value))
    tokens, scores = {}, {}
    for (c, g), seq in calls.items():
        symbols = "".join(seq)
        check(all(len(set(symbols[n:n+4])) == 1 for n in range(0, 2048, 4)), "Hidden bits leak")
        tokens.setdefault(c, {})[g] = symbols
        hits = sum(int(z) == t for z, t in zip(symbols, targets, strict=True))
        check(hits <= (1536 if hidden and task == "BA" else 2048), "Exceeds channel ceiling")
        scores.setdefault(c, {})[g] = hits
    return tokens, scores


def inspect_run(row, trace, seed, hidden, first):
    check((row["seed"], row["hidden"], row["first"]) == (seed, hidden, first), "Wrong curriculum")
    bank = {}
    for p, order in enumerate((first, first[::-1])):
        bank[order] = inspect_bank(trace[order], row["branches"][order], seed, p, order, hidden)
        if not p:
            signal, scores = exhaust(bank, first, hidden, False)
            check(trace[first]["before"] == signal and row["before"] == scores, "Before counts")
    for order, branch in row["branches"].items():
        for mode in ("after", "swap"):
            bits, scores = exhaust(bank, order, hidden, mode == "swap")
            check(bits == trace[order][mode] and scores == branch[mode], "Deployment or cue swap")
    stable = trace[first]["before"] == trace[first]["after"]
    check(row["stable"] == stable, "Changed old branch")
    for c, g in product(MODES, FILTERS):
        passed = stable
        for order, branch in row["branches"].items():
            model, _, keep = bank[order][c]
            hits = branch["after"][c][g]
            if hidden and order == "BA":
                passed &= not keep[g] and hits == 1536
            else:
                correct = [1, 4] if order == "AB" else [3, 7]
                passed &= keep[g] and model["pair"] == correct and hits == 2048
        check(row["passed"][c][g] == passed, "Decision")


def verify(folder):
    files = ("summary.json", "evidence.json", "comparison.html")
    manifest = "".join(f"{hashlib.sha256((folder/f).read_bytes()).hexdigest()}  {f}\n" for f in files)
    check((folder/"SHA256SUMS").read_text() == manifest, "Checksums")
    payload, evidence, page = [(folder/f).read_text(encoding="utf-8") for f in files]
    template = Path(__file__).with_name("cue_branches.html.in").read_text(encoding="utf-8")
    check(template.count("__RESULTS__") == 1 and page == template.replace("__RESULTS__", payload.strip()),
          "Viewer has incorrect data or markup")
    report, trace = json.loads(payload), json.loads(evidence)
    check(report["budget_per_branch"] == dict(symbols=23168, rewards=23168, activity_bits=18560),
          "Message budget")
    plans = list(product((0, 1), (False, True), ("AB", "BA")))
    for args, summary, detail in zip(plans, report["runs"], trace, strict=True):
        inspect_run(summary, detail, *args)
    for c, g in product(MODES, FILTERS):
        check(report["passed"][c][g] == all(r["passed"][c][g] for r in report["runs"]), "Final decision")
    print("Checked 12,288 training scenes, 576 four-symbol candidates and 32 validation traces.")
    print("Checked 327,680 frozen answers, all gates, the standalone viewer data and file hashes.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
