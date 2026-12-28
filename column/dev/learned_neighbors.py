"""Column 32. Shortlist senders beyond a common rhythm, then let Reserve compete."""

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
from random import Random
from time import process_time

from error_reserve import Local
from output_name import next_output

SEEDS = (3201, 3202)
N, WIDTH, K = 8, 24, 6
SORT, BREAK, END, TEST = 128, 384, 640, 256
PAIRS = tuple(combinations(range(WIDTH), 2))
INDEX = {p: i for i, p in enumerate(PAIRS)}
ARMS = ("Adjusted", "Raw", "Fixed", "Shuffled", "Open", "Wide")
# Additional updates instead of 24 sender statistics per observation, plus
# 2 x 128 slots for population totals, the last score computations and sorting.
EXTRA = WIDTH + 2


def setup(seed):
    rng = Random(f"layout-{seed}")
    layout = rng.sample(range(WIDTH), WIDTH)
    fixed = [sorted(rng.sample(range(WIDTH), K)) for _ in range(N)]
    while True:
        permutation = rng.sample(range(N), N)
        if all(i != x for i, x in enumerate(permutation)):
            break
    flips = [sorted(rng.sample(range(END), 6)) for _ in range(N)]
    return dict(layout=layout, fixed=fixed, permutation=permutation, flips=flips)


def scene(draw, layout, high, copies, rhythm, hidden):
    p = (24 if high else 8) if rhythm else 16
    q = (31 if high else 1) if rhythm else 16
    original = [int(z < p) for z in draw[:N]]
    alias = original if copies else [int(z < p) for z in draw[N:2*N]]
    strong = [int(z < q) for z in draw[2*N:WIDTH]]
    parents = [int(z < p) for z in draw[WIDTH:]] if hidden else original
    x = [0] * WIDTH
    for i, z in zip(layout, original + alias + strong, strict=True):
        x[i] = z
    return x, [a & b for a, b in zip(parents, parents[1:] + parents[:1])]


def stream(seed, layout, hidden, probe=None):
    rng = Random(f"{'test' if probe else 'learn'}-{seed}")
    for t in range(TEST if probe else END):
        copies, rhythm = probe or (t < BREAK, True)
        draw = [rng.randrange(32) for _ in range(WIDTH + N)]
        yield scene(draw, layout, (t//16) % 2, copies, rhythm, hidden)


def bits(row):
    return "".join(map(str, row))


def encode(rows):
    return [bits(x+y) for x, y in rows]


def weigh(counts):
    # For one stratum n * |cov(x, y)| = |n00 n11 - n10 n01| / n.
    a, b, c, d = counts
    return abs(a*d-b*c) / max(1, a+b+c+d)


class Sorter:
    def __init__(self):
        self.bins = [[[0]*4, [0]*4] for _ in range(WIDTH)]

    def observe(self, x, report, total):
        for strata, z in zip(self.bins, x):
            high = 2*(total-z) > WIDTH-1
            strata[high][2*z + report] += 1

    def order(self):
        adjusted, raw = [], []
        for lo, hi in self.bins:
            adjusted.append(weigh(lo)+weigh(hi))
            raw.append(weigh([u+v for u, v in zip(lo, hi)]))
        return dict(Adjusted=adjusted, Raw=raw)


def shortlist(scores):
    return sorted(sorted(range(WIDTH), key=scores.__getitem__, reverse=True)[:K])


def links(arm, config, scores):
    if arm in ("Wide", "Open"):
        return [list(range(WIDTH)) for _ in range(N)]
    if arm == "Fixed":
        return config["fixed"]
    if arm == "Shuffled":
        return [shortlist(scores[i]["Adjusted"]) for i in config["permutation"]]
    return [shortlist(row[arm]) for row in scores]


def patch(x, i):
    a, b = PAIRS[i]
    return 2*x[a] + x[b]


class Contest:
    """One receiver. A permanently closed link would confound pair coverage."""
    def __init__(self):
        self.cells = {i: Local(True) for i in range(len(PAIRS))}
        self.vote = 0
        self.pending = None
        self.keys = {i: self.priority(c) for i, c in self.cells.items()}
        self.lead = 0

    @staticmethod
    def priority(c):
        return (not c.retired, *c.priority())

    def connect(self, inputs):
        keep = [INDEX[p] for p in combinations(inputs, 2)]
        self.cells = {i: self.cells[i] for i in keep}
        self.keys = {i: self.keys[i] for i in keep}
        self.lead = max(self.keys, key=self.keys.get)

    def state(self):
        c = self.cells[self.lead]
        return [self.lead, c.entries(), bool(c.retired), int(self.vote > 0)]

    def choose(self, width):
        order = sorted(self.cells, key=lambda i: self.cells[i].seen)
        order.remove(self.lead)
        return [self.lead, *order[:width-1]]

    def predict(self, x, width):
        if self.pending is not None:
            raise ValueError("Feedback is outstanding")
        active = self.choose(width)
        assert len(active) == width
        signals = [(i, patch(x, i)) for i in active]
        leader = self.cells[self.lead]
        vote = leader.table[signals[0][1]]
        guess = vote or 0
        self.pending = signals, guess
        return guess, [active, leader.entries(), int(bool(leader.retired)), int(self.vote > 0)]

    def feedback(self, correct):
        signals, guess = self.pending
        report = guess if correct else 1-guess
        self.vote += 2*report - 1
        for i, symbol in signals:
            cell = self.cells[i]
            # Reapply the original threshold after this update, demoting
            # over-budget pairs while retaining competition even when all fail.
            cell.retired = None
            cell.teach(symbol, report)
            self.keys[i] = self.priority(cell)
        self.lead = max(self.keys, key=self.keys.get)
        self.pending = None
        return report


def learn(arm, config, rows, noisy):
    nets = [Contest() for _ in range(N)]
    sorters = [Sorter() for _ in nets] if arm != "Wide" else []
    traces = [[] for _ in nets]
    scores, snapshots = [], {}
    for t, (x, y) in enumerate(rows):
        width = 2 + EXTRA * (arm == "Wide" and t < SORT)
        if sorters and t < SORT:
            total = sum(x)
        for j, net in enumerate(nets):
            guess, record = net.predict(x, width)
            hit = int(guess == y[j]) ^ int(noisy and t in config["flips"][j])
            report = net.feedback(hit)
            if sorters and t < SORT:
                sorters[j].observe(x, report, total)
            traces[j].append(record)
        if t+1 == SORT:
            scores = [s.order() for s in sorters]
            groups = links(arm, config, scores)
            for net, group in zip(nets, groups):
                net.connect(group)
        if t+1 in (BREAK, END):
            snapshots[str(t+1)] = [net.state() for net in nets]
    return dict(scores=scores, links=groups, trace=traces, snapshots=snapshots)


def answers(x, y, state):
    pair, table, demoted, majority = state
    vote = table[patch(x, pair)]
    error = int(vote == '1') ^ y
    tied = int(vote == '.')
    refuse = int(bool(demoted or tied))
    fallback = majority ^ y
    return (error, tied, refuse, fallback, refuse * error * (1-fallback),
            refuse * (1-error) * fallback)


def totals(events):
    names = ("errors", "ties", "refusals", "constant_errors", "saved", "lost")
    return dict(n=len(events), **dict(zip(names, map(sum, zip(*events)))))


def summarize(rec, config, rows, tests, hidden):
    t0 = rec["snapshots"][str(BREAK)]
    t1 = rec["snapshots"][str(END)]
    log, outcomes, details = [], [], []
    for j, history in enumerate(rec["trace"]):
        states = [[checks[0], table, low, majority] for checks, table, low, majority in history]
        events = [answers(x, y[j], s) for s, (x, y) in zip(states, rows, strict=True)]
        outcomes.extend((e[0], e[1]) for e in events[BREAK:])
        log.append(events)
        a, b = j, (j+1) % N
        layout = config["layout"]
        truth = INDEX[tuple(sorted((layout[a], layout[b])))]
        copies = {INDEX[tuple(sorted((layout[a+i], layout[b+k])))]
                  for i in (0, N) for k in (0, N)} - {truth}
        stable = None
        for elapsed, state in enumerate(states[BREAK:]+[t1[j]]):
            if state[0] == truth and state[1] == '0001':
                if stable is None:
                    stable = elapsed
            else:
                stable = None
        details.append(dict(
            alias=None if hidden else t0[j][0] in copies and t0[j][1] == '0001',
            retained=None if hidden else set(PAIRS[truth]).issubset(rec["links"][j]),
            recovery=None if hidden else stable,
            errors=sum(e[0] for e in events[BREAK:])))
    probes = {}
    for when, states in (("before", t0), ("after", t1)):
        probes[when] = {name: totals([answers(x, y[j], s) for j, s in enumerate(states)
                                     for x, y in examples]) for name, examples in tests.items()}
    summaries = {name: totals([e for history in log for e in history[start:end]])
                 for name, start, end in (("calibration", 0, SORT), ("acquire", SORT, BREAK),
                                          ("broken", BREAK, END))}
    summaries.update(probes=probes, receivers=details,
                     messages=sum(len(r[0]) for history in rec["trace"] for r in history))
    return summaries, outcomes


def compare(results, calls, other):
    a, b = results["Adjusted"], results[other]
    strict = [(u, v) for (u, tx), (v, ty) in zip(calls["Adjusted"], calls[other], strict=True)
              if not tx and not ty]
    left, right = sum(u for u, v in strict), sum(v for u, v in strict)
    fair = "broken_fair"
    return dict(strict_n=len(strict), adjusted=left, control=right,
                stream=a["broken"]["errors"] < b["broken"]["errors"],
                strict=left < right,
                fair=a["probes"]["after"][fair]["errors"] < b["probes"]["after"][fair]["errors"])


def experiment():
    summaries, archives = {}, {}
    costs = dict.fromkeys(ARMS, 0.)
    for seed in SEEDS:
        config = setup(seed)
        for hidden in (False, True):
            rows = list(stream(seed, config["layout"], hidden))
            tests = {f"{cs}_{rs}": list(stream(seed, config["layout"], hidden, (copy, rhythm)))
                     for copy, cs in enumerate(("broken", "aligned"))
                     for rhythm, rs in enumerate(("fair", "rhythm"))}
            for noisy in (False, True):
                name = f"{seed}-{'hidden' if hidden else 'visible'}-{'flips' if noisy else 'clean'}"
                print(name, flush=True)
                records, stats, calls = {}, {}, {}
                for arm in ARMS:
                    start = process_time()
                    rec = learn(arm, config, rows, noisy)
                    costs[arm] += process_time() - start
                    records[arm] = rec
                    stats[arm], calls[arm] = summarize(rec, config, rows, tests, hidden)
                    if arm != "Wide":
                        assert stats[arm]["messages"] == N*END*2
                        assert rec["scores"] == records["Adjusted"]["scores"]
                        for j, history in enumerate(rec["trace"]):
                            assert history[:SORT] == records["Adjusted"]["trace"][j][:SORT]
                checks = {} if hidden else {arm: compare(stats, calls, arm) for arm in ARMS[1:]}
                summaries[name] = dict(stats=stats, checks=checks)
                archives[name] = dict(config=config, training=encode(rows),
                                      tests={k: encode(v) for k, v in tests.items()}, records=records)
    gates = {arm: all(all(r["checks"][arm][k] for k in ("stream", "strict", "fair"))
                      for r in summaries.values() if r["checks"]) for arm in ARMS[1:]}
    return dict(gates=gates, cases=summaries), dict(pairs=PAIRS, cases=archives), costs


def data(obj):
    return json.dumps(obj, separators=(',', ':'))


def files(summary, archive):
    examples = {}
    for name, row in archive["cases"].items():
        timeline = {arm: dict(links=rec["links"], trace=[
            [[checks[0], table, demoted] for checks, table, demoted, fallback in log[BREAK-8:]]
            for log in rec["trace"]]) for arm, rec in row["records"].items()}
        examples[name] = dict(layout=row["config"]["layout"], rows=row["training"][BREAK-8:],
                              arms=timeline)
    template = Path(__file__).with_suffix(".html.in").read_text()
    page = template.replace("__EXAMPLES__", data(examples)).replace("__SUMMARY__", data(summary))
    page = page.replace("__PAIRS__", data(PAIRS))
    return {"summary.json": json.dumps(summary, indent=2)+"\n",
            "evidence.json": data(archive)+"\n", "comparison.html": page}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or Path(next_output(32, "connections"))
    if out.exists():
        raise FileExistsError(out)
    summary, archive, costs = experiment()
    generated = files(summary, archive)
    generated["cpu.json"] = json.dumps(costs, indent=2)+"\n"
    out.mkdir(parents=True)
    checksums = []
    for path, content in generated.items():
        blob = content.encode()
        checksums.append(f"{hashlib.sha256(blob).hexdigest()}  {path}\n")
        (out / path).write_bytes(blob)
    (out / "SHA256SUMS").write_text("".join(checksums))
    print("Gates by control", summary["gates"], "CPU seconds", costs)
    print(out)


if __name__ == "__main__":
    main()
