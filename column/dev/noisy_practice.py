"""C63. Continue C61 sensor errors after wiring, until copies separate."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import learned_neighbors as base
import noisy_links as c61

REFERENCE = {
    "summary": "4038a65b7f1881a9fb4336619c74190da425a42b10354ec37cb47f7c83ff24df",
    "evidence": "a99eb563cfb7d52b9faac0be2bc427b66b0d8e42bd4de5948fa17b369996311c",
}
COHORTS = {"original": c61.SEEDS, "fresh": (6301, 6302)}
DURATIONS = {"Short": base.SORT, "Long": base.BREAK}


def reference(folder):
    selected = {}
    for name, digest in REFERENCE.items():
        blob = (folder/(name+".json")).read_bytes()
        if sha256(blob).hexdigest() != digest:
            raise ValueError(f"Wrong C61 {name}")
        selected[name] = {k: v for k, v in json.loads(blob)["cases"].items() if k.endswith("-2")}
        assert len(selected[name]) == 16
    return selected


def match(short, long):
    """All changes are confined to the practice observations before copy separation."""
    assert short["config"] == long["config"] and short["tests"] == long["tests"]
    for t, (x, y) in enumerate(zip(short["training"], long["training"], strict=True)):
        if base.SORT <= t < base.BREAK:
            assert x[base.WIDTH:] == y[base.WIDTH:]
        else:
            assert x == y
    for arm in base.ARMS:
        a, b = short["records"][arm], long["records"][arm]
        assert a["links"] == b["links"] and a["scores"] == b["scores"]
        for old, new in zip(a["trace"], b["trace"], strict=True):
            assert old[:base.SORT] == new[:base.SORT]


def kind(state, j, layout, hidden):
    if hidden:
        return None
    if state[1] == "0001":
        roles = [layout.index(i) for i in base.PAIRS[state[0]]]
        if {r % 8 for r in roles} == {j, (j+1) % 8} and max(roles) < 16:
            return "original" if max(roles) < 8 else "copy"
    return "other"


def receiver_data(record, hidden):
    """Trace the two frozen checkpoints and every 32 live trials between them."""
    layout = record["config"]["layout"]
    rows = [list(map(int, x)) for x in record["training"]]
    probe = [list(map(int, x)) for x in record["tests"]["broken_fair"]]
    receivers = {}
    for arm, rec in record["records"].items():
        receivers[arm] = []
        for j, history in enumerate(rec["trace"]):
            before, after = [rec["snapshots"][str(t)][j] for t in (base.BREAK, base.END)]
            events = []
            for row, (active, table, low, majority) in zip(rows, history, strict=True):
                events.append(base.answers(row, row[24+j], [active[0], table, low, majority]))
            by_block = [sum(e[0] for e in events[t:t+32]) for t in range(128, 640, 32)]
            receivers[arm].append(dict(
                start=kind(before, j, layout, hidden), end=kind(after, j, layout, hidden),
                fair_start=sum(base.answers(x, x[24+j], before)[0] for x in probe),
                low_start=before[2], low_end=after[2],
                low_live=sum(e[2] for e in history[384:]),
                flags=sum(e[2] for e in events[384:]), errors=by_block))
    return receivers


def trial(args):
    seed, mode, feedback = args
    key = f"{seed}-{mode}-{feedback}-2"
    records, reports, cpu = {}, {}, {}
    for name, duration in DURATIONS.items():
        k, report, record, times = c61.trial((*args, c61.PRIMARY), through=duration)
        assert key == k
        records[name], cpu[name] = record, times
        reports[name] = dict(summary=report, details=receiver_data(record, mode == "hidden"))
    match(records["Short"], records["Long"])
    for field in ("profiles", "rescued"):
        assert reports["Short"]["summary"].get(field) == reports["Long"]["summary"].get(field)
    return key, reports, records, cpu


def decision(cases):
    tests = {}
    for group, seeds in COHORTS.items():
        tests[group] = {}
        for duration in DURATIONS:
            reports = {k: v[duration]["summary"] for k, v in cases.items()}
            scores = c61.decision(reports, seeds=seeds)

            def lifetime(arm, seed, feedback):
                s = reports[f"{seed}-visible-{feedback}-2"]["stats"][arm]
                return sum(s[part]["errors"] for part in ("calibration", "acquire", "broken"))

            scores["lifetime"] = {
                a: all(lifetime("Adjusted", s, f) < lifetime(a, s, f)
                       for s, f in product(seeds, ("clean", "flips"))) for a in base.ARMS[1:]}
            tests[group][duration] = scores
    return dict(tests=tests, survives=all(v["advantage"] for g in tests.values() for v in g.values()))


def experiment(folder, jobs):
    prior = reference(folder)
    cases, records = {}, {}
    cpu = {name: dict.fromkeys(base.ARMS, 0.) for name in DURATIONS}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for group, seeds in COHORTS.items():
            inputs = product(seeds, ("visible", "hidden"), ("clean", "flips"))
            for k, reports, evidence, times in pool.map(trial, inputs):
                if group == "original":
                    assert prior["evidence"][k] == evidence["Short"]
                    assert prior["summary"][k] == reports["Short"]["summary"]
                cases[k], records[k] = reports, evidence
                for duration, costs in times.items():
                    for a, seconds in costs.items():
                        cpu[duration][a] += seconds
            print("Matched", group, "discovery and wiring", flush=True)
    summary = dict(cases=cases, decision=decision(cases), reference=REFERENCE)
    return summary, dict(cases=records, pairs=base.PAIRS), cpu


def main():
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    out = args.out or Path(base.next_output(63, "noisy_practice"))
    if out.exists():
        raise FileExistsError(out)
    report, archive, cpu = experiment(args.base, args.jobs)
    template = Path(__file__).with_suffix(".html.in").read_text()
    files = {"summary.json": json.dumps(report, indent=2)+"\n",
             "cpu.json": json.dumps(cpu, indent=2)+"\n",
             "evidence.json": base.data(archive)+"\n",
             "comparison.html": template.replace("__SUMMARY__", base.data(report))}
    out.mkdir(parents=True)
    for name, text in files.items():
        (out/name).write_text(text)
    (out/"SHA256SUMS").write_text("".join(
        f"{sha256(text.encode()).hexdigest()}  {name}\n" for name, text in files.items()))
    print(report["decision"], cpu, out)


if __name__ == "__main__":
    main()
