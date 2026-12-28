"""C34. The C32 discovery stream with four sender positions per receiver."""
import argparse
import hashlib
import json
from pathlib import Path
from random import Random
from time import process_time

import learned_neighbors as base

LIMIT = 4
SIX = {
    "summary": "6438b3472c4693e22688ace84b1a8145caa9878153a8fca5e8f7bd97ae80a38f",
    "evidence": "08d316bf49e9fd326856f730fbdd3dbbe81d9925b5ffcc9e1a5698fb2da0f005",
}


def six(root):
    results = []
    for name, digest in SIX.items():
        blob = (root / (name + ".json")).read_bytes()
        if hashlib.sha256(blob).hexdigest() != digest:
            raise ValueError(f"C32 {name} checksum mismatch")
        results.append(json.loads(blob))
    return results


def setup(seed):
    """Keep the original random stream. Unsorting Fixed by ID would bias the subset."""
    cfg = base.setup(seed)
    rng = Random(f"layout-{seed}")
    assert cfg["layout"] == rng.sample(range(base.WIDTH), base.WIDTH)
    draws = [rng.sample(range(base.WIDTH), 6) for _ in range(base.N)]
    assert cfg["fixed"] == list(map(sorted, draws))
    return dict(cfg, fixed=[sorted(draw[:LIMIT]) for draw in draws])


def select(arm, cfg, scores):
    if arm in ("Wide", "Open", "Fixed"):
        return base.links(arm, cfg, scores)
    order = cfg["permutation"] if arm == "Shuffled" else range(base.N)
    rank = "Raw" if arm == "Raw" else "Adjusted"
    return [sorted(sorted(range(base.WIDTH), key=scores[j][rank].__getitem__,
                          reverse=True)[:LIMIT]) for j in order]


def train(arm, cfg, rows, noisy, *, contest=base.Contest):
    """Use C32 ballots and sorter. Restrict the competition only once."""
    nets = [contest() for _ in range(base.N)]
    sorters = [base.Sorter() for _ in nets] if arm != "Wide" else []
    traces = [[] for _ in nets]
    snapshots = {}
    for t, (x, y) in enumerate(rows):
        width = 2 + base.EXTRA * (arm == "Wide" and t < base.SORT)
        if sorters and t < base.SORT:
            total = sum(x)
        for j, net in enumerate(nets):
            guess, record = net.predict(x, width)
            hit = int(guess == y[j]) ^ int(noisy and t in cfg["flips"][j])
            report = net.feedback(hit)
            if sorters and t < base.SORT:
                sorters[j].observe(x, report, total)
            traces[j].append(record)
        if t+1 == base.SORT:
            scores = [s.order() for s in sorters]
            links = select(arm, cfg, scores)
            for net, group in zip(nets, links, strict=True):
                net.connect(group)
        if t+1 in (base.BREAK, base.END):
            snapshots[str(t+1)] = [net.state() for net in nets]
    return dict(scores=scores, links=links, trace=traces, snapshots=snapshots)


def unchanged(case, cfg, rows, tests):
    assert case["training"] == base.encode(rows)
    assert case["tests"] == {k: base.encode(v) for k, v in tests.items()}
    for k in ("permutation", "layout", "flips"):
        assert case["config"][k] == cfg[k]


def match(rec, stats, old, earlier, arm):
    assert stats["messages"] == earlier["messages"]
    assert rec["scores"] == old["scores"]
    if arm in ("Open", "Wide"):
        assert rec == old and stats == earlier
    for a, b, c, d in zip(rec["trace"], old["trace"], rec["links"], old["links"], strict=True):
        assert a[:base.SORT] == b[:base.SORT]
        if arm not in ("Open", "Wide"):
            assert len(c) == len(set(c)) == LIMIT and set(c) < set(d)


def diagnose(row, summary, reference):
    """Evaluator only. Compare retained connections with exact original and copy IDs."""
    layout = row["config"]["layout"]
    profiles = {}
    for arm in ("Adjusted", "Raw"):
        rec = row["records"][arm]
        profiles[arm] = []
        for j in range(base.N):
            truth = [layout[j], layout[(j+1) % base.N]]
            copies = [layout[base.N+j], layout[base.N+(j+1) % base.N]]
            scores = rec["scores"][j][arm]
            order = sorted(range(base.WIDTH), key=lambda i: (-scores[i], i))
            assert all(scores[a] == scores[b] for a, b in zip(truth, copies))
            assert sorted(order[:LIMIT]) == rec["links"][j]
            assert sorted(order[:6]) == reference["records"][arm]["links"][j]
            kept = set(order[:LIMIT])
            assert summary["stats"][arm]["receivers"][j]["retained"] == (set(truth) <= kept)
            profiles[arm].append(dict(
                originals=len(kept.intersection(truth)), copies=len(kept.intersection(copies)),
                rhythm=len(kept.intersection(layout[16:])),
                ranks=[order.index(i)+1 for i in truth+copies],
                cut_tie=scores[order[LIMIT-1]] == scores[order[LIMIT]]))
    return profiles


def decision(cases, gates):
    rescued = lost = 0
    no_reversal = True
    for case in cases.values():
        if not case["checks"]:
            continue
        groups = case["profiles"]
        a, b = groups["Adjusted"], groups["Raw"]
        diff = sum(x["originals"] == 2 for x in a) - sum(x["originals"] == 2 for x in b)
        no_reversal &= diff >= 0
        lost += diff
        rescued += sum(x["originals"] == 2 and y["originals"] < 2 and y["rhythm"] > 0
                       for x, y in zip(a, b, strict=True))
    return dict(extra_intact=lost, no_reversal=no_reversal, rescued_with_decoy=rescued,
                advantage=gates["Raw"] and lost > 0 and no_reversal and rescued > 0)


def experiment(base_dir):
    prior, evidence = six(base_dir)
    cases, records = {}, {}
    costs = dict.fromkeys(base.ARMS, 0.)
    for name, previous in evidence["cases"].items():
        print(name, flush=True)
        seed, mode, dose = name.split("-")
        cfg = setup(int(seed))
        hidden = mode == "hidden"
        rows = list(base.stream(int(seed), cfg["layout"], hidden))
        tests = {f"{cs}_{rs}": list(base.stream(int(seed), cfg["layout"], hidden, (copy, rhythm)))
                 for copy, cs in enumerate(("broken", "aligned"))
                 for rhythm, rs in enumerate(("fair", "rhythm"))}
        unchanged(previous, cfg, rows, tests)
        arms, stats, calls = {}, {}, {}
        for arm in base.ARMS:
            start = process_time()
            rec = train(arm, cfg, rows, dose == "flips")
            costs[arm] += process_time()-start
            stats[arm], calls[arm] = base.summarize(rec, cfg, rows, tests, hidden)
            match(rec, stats[arm], previous["records"][arm], prior["cases"][name]["stats"][arm], arm)
            arms[arm] = rec
        checks = {} if hidden else {arm: base.compare(stats, calls, arm) for arm in base.ARMS[1:]}
        cases[name] = dict(stats=stats, checks=checks)
        records[name] = dict(config=cfg, training=base.encode(rows), records=arms,
                             tests={k: base.encode(v) for k, v in tests.items()})
        if not hidden:
            cases[name]["profiles"] = diagnose(records[name], cases[name], previous)
    gates = {a: all(c["checks"][a][k] for c in cases.values() if c["checks"]
                    for k in ("stream", "strict", "fair")) for a in base.ARMS[1:]}
    summary = dict(cases=cases, gates=gates, decision=decision(cases, gates), baseline=SIX)
    return summary, dict(cases=records, pairs=base.PAIRS), costs


def main():
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or Path(base.next_output(34, "four_links"))
    if out.exists():
        raise FileExistsError(out)
    summary, archive, costs = experiment(args.base)
    out.mkdir(parents=True)
    (out/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    (out/"evidence.json").write_text(base.data(archive)+"\n")
    (out/"cpu.json").write_text(json.dumps(costs, indent=2)+"\n")
    digest = [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n"
              for f in sorted(out.glob("*.json"))]
    (out/"SHA256SUMS").write_text("".join(digest))
    print(summary["gates"], summary["decision"], costs)
    print(out)


if __name__ == "__main__":
    main()
