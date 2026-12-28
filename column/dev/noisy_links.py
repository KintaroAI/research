"""C61. Corrupt observed bits and their copies during C34 discovery only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from time import process_time

import four_links as c34
import learned_neighbors as base

SEEDS = (3201, 3202, 6101, 6102)
DOSES = (0, 1, 2, 4)  # eighths
PRIMARY = 2
REFERENCE = {
    "summary": "1fb6d45d50e28fa25eae7a66abc290201e7d08150312a8f797e7aaa73814b8ce",
    "evidence": "2a1b6d63cccc710c3992391a74ec55b058db7dbdfb43965166c496274f34d60f",
}


def observed(seed, layout, hidden, dose, *, through=base.SORT):
    """The environment draws the target before applying any sensor error."""
    rng = Random(f"C61-observation-{seed}")
    for t, (x, y) in enumerate(base.stream(seed, layout, hidden)):
        if t < through:
            for i in range(0, base.N, 2):
                if rng.randrange(8) < dose:
                    x[layout[i]] ^= 1
                    x[layout[i+base.N]] ^= 1
        yield x, y


def profile(layout, j, kept, scores):
    """Evaluator only. Keep the C34 rank convention, then count strict displacements."""
    original = [j, (j+1) % base.N]
    a, b, c, d = ids = [layout[k+offset] for offset in (0, base.N) for k in original]
    assert scores[a] == scores[c] and scores[b] == scores[d]
    weak = ids[j % 2]
    order = sorted(range(base.WIDTH), key=lambda i: (-scores[i], i))
    assert sorted(order[:4]) == kept
    decoys = set(kept).intersection(layout[2*base.N:])
    return dict(originals=(a in kept)+(b in kept), copies=(c in kept)+(d in kept),
                rhythm=len(decoys), ranks=[order.index(i)+1 for i in ids],
                cut_tie=scores[order[3]] == scores[order[4]],
                strictly_above=sum(scores[i] > scores[weak] for i in decoys))


def is_rescue(j, adjusted, raw):
    # A tie between decoys alone cannot give the weak original a place.
    strong = 1-j % 2
    return (adjusted["originals"] == adjusted["copies"] == 2 and not adjusted["cut_tie"]
            and raw["strictly_above"] == 2
            and max(raw["ranks"][strong::2]) <= 4)


def trial(args, *, through=base.SORT, contest=base.Contest):
    seed, mode, feedback, dose = args
    key = f"{seed}-{mode}-{feedback}-{dose}"
    hidden = mode == "hidden"
    cfg = c34.setup(seed)
    layout = cfg["layout"]
    rows = list(observed(seed, layout, hidden, dose, through=through))
    arms, costs = {}, {}
    # C34 handles the correctness bit. The loop has no source roles or sensor mask.
    config = {k: cfg[k] for k in ("flips", "fixed", "permutation")}
    for arm in base.ARMS:
        start = process_time()
        rec = c34.train(arm, config, rows, feedback == "flips", contest=contest)
        costs[arm] = process_time() - start
        arms[arm] = rec
        if arm != "Wide":
            assert rec["scores"] == arms["Adjusted"]["scores"]
            for a, b in zip(rec["trace"], arms["Adjusted"]["trace"], strict=True):
                assert a[:base.SORT] == b[:base.SORT]

    tests = {f"{cs}_{rs}": list(base.stream(seed, layout, hidden, (copy, rhythm)))
             for copy, cs in enumerate(("broken", "aligned"))
             for rhythm, rs in enumerate(("fair", "rhythm"))}
    stats, calls, fair = {}, {}, {}
    for arm, rec in arms.items():
        stats[arm], calls[arm] = base.summarize(rec, cfg, rows, tests, hidden)
        assert stats[arm]["messages"] == (36_864 if arm == "Wide" else 10_240)
        fair[arm] = [sum(base.answers(x, y[j], state)[0] for x, y in tests["broken_fair"])
                     for j, state in enumerate(rec["snapshots"][str(base.END)])]
        assert sum(fair[arm]) == stats[arm]["probes"]["after"]["broken_fair"]["errors"]
    checks = {} if hidden else {a: base.compare(stats, calls, a) for a in base.ARMS[1:]}
    summary = dict(stats=stats, checks=checks, fair=fair)
    if not hidden:
        profiles = {a: [profile(layout, j, rec["links"][j], score[a])
                        for j, score in enumerate(rec["scores"])]
                    for a, rec in arms.items() if a in ("Adjusted", "Raw")}
        summary["profiles"] = profiles
        summary["rescued"] = [is_rescue(j, x, y) for j, (x, y) in enumerate(
            zip(profiles["Adjusted"], profiles["Raw"], strict=True))]
    evidence = dict(config=cfg, training=base.encode(rows), records=arms,
                    tests={k: base.encode(v) for k, v in tests.items()})
    return key, summary, evidence, costs


def decision(cases, *, seeds=SEEDS):
    """Apply the prespecified test only to visible quarter-noise cases."""
    primary = {(seed, f): cases[f"{seed}-visible-{f}-{PRIMARY}"]
               for seed in seeds for f in ("clean", "flips")}
    gates = {a: all(case["checks"][a][k] for case in primary.values()
                    for k in ("stream", "strict", "fair")) for a in base.ARMS[1:]}
    diffs = []
    saved = {str(s): 0 for s in seeds}
    live, fair = [0, 0], [0, 0]
    for (seed, _), case in primary.items():
        kept = []
        for i, arm in enumerate(("Adjusted", "Raw")):
            receivers = case["stats"][arm]["receivers"]
            kept.append(sum(r["retained"] for r in receivers))
            for j, rescued in enumerate(case["rescued"]):
                if rescued:
                    live[i] += receivers[j]["errors"]
                    fair[i] += case["fair"][arm][j]
        saved[str(seed)] += sum(case["rescued"])
        diffs.append(kept[0] - kept[1])
    advantage = (gates["Raw"] and sum(diffs) > 0 and min(diffs) >= 0
                 and min(saved.values()) > 0 and live[0] < live[1] and fair[0] < fair[1])
    return dict(gates=gates, extra_intact=sum(diffs), no_reversal=min(diffs) >= 0,
                rescued=saved, live=live, fair=fair, advantage=advantage)


def reference(folder):
    prior = {}
    for name, digest in REFERENCE.items():
        blob = (folder / (name+".json")).read_bytes()
        if sha256(blob).hexdigest() != digest:
            raise ValueError(f"Wrong C34 {name}")
        prior[name] = json.loads(blob)["cases"]
    return prior


def check_zero(prior, key, report, record):
    original = prior["summary"][key]
    assert record == prior["evidence"][key]
    for k in ("stats", "checks"):
        assert report[k] == original[k]
    for a, profiles in original.get("profiles", {}).items():
        for old, new in zip(profiles, report["profiles"][a], strict=True):
            assert old == {k: new[k] for k in old}


def experiment(folder, jobs):
    prior = reference(folder)
    cases, records = {}, {}
    cpu = dict.fromkeys(base.ARMS, 0.)
    with ProcessPoolExecutor(max_workers=jobs) as workers:
        for dose in DOSES:
            inputs = product(SEEDS, ("visible", "hidden"), ("clean", "flips"), (dose,))
            for key, report, evidence, times in workers.map(trial, inputs):
                if dose == 0 and int(key.split("-")[0]) in base.SEEDS:
                    check_zero(prior, key[:-2], report, evidence)
                cases[key], records[key] = report, evidence
                for arm, t in times.items():
                    cpu[arm] += t
            print(f"Finished {dose}/8 observation error", flush=True)
    summary = dict(cases=cases, decision=decision(cases), reference=REFERENCE)
    return summary, dict(cases=records, pairs=base.PAIRS), cpu


def viewer(summary, records):
    template = Path(__file__).with_suffix(".html.in").read_text()
    cases = {k: dict(layout=v["config"]["layout"], scores=v["records"]["Adjusted"]["scores"],
                     links={a: r["links"] for a, r in v["records"].items()})
             for k, v in records["cases"].items()}
    return template.replace("__SUMMARY__", base.data(summary)).replace("__LINKS__", base.data(cases))


def main():
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    out = args.out or Path(base.next_output(61, "noisy_links"))
    if out.exists():
        raise FileExistsError(out)
    summary, records, costs = experiment(args.base, args.jobs)
    out.mkdir(parents=True)
    files = {"summary.json": json.dumps(summary, indent=2)+"\n",
             "cpu.json": json.dumps(costs, indent=2)+"\n",
             "evidence.json": base.data(records)+"\n",
             "comparison.html": viewer(summary, records)}
    for name, text in files.items():
        (out/name).write_text(text)
    (out/"SHA256SUMS").write_text("".join(
        f"{sha256(text.encode()).hexdigest()}  {name}\n" for name, text in files.items()))
    print(summary["decision"], costs, out)


if __name__ == "__main__":
    main()
