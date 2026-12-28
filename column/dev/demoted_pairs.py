"""C67. Use the leader's local demotion bit to choose the challenger."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import learned_neighbors as base
import noisy_links as c61
import noisy_practice as c63
import waiting_pairs as c64

REFERENCE = {
    "summary": "4c7722f70e5c5311bf929b2c12c93a666473b61189297aee6fb67cb989e62758",
    "evidence": "603231a62b85ca342d9227da573d495bd0863febd7ddb07eee3a54c391e98876",
}
COHORTS = {"original": c64.COHORTS["original"] + c64.COHORTS["fresh"],
           "fresh": (6701, 6702, 6703, 6704)}
FIXED = ("Count", "Wait")


class Local(c64.Waiting):
    """A demoted leader implies every candidate is demoted by the first rank key."""
    def choice(self):
        if self.cells[self.lead].retired:
            return super().choice()
        return base.Contest.choose(self, 2)[1]


def branches(trace, links):
    """Post-run only. Lowercase means the unused schedule proposed the same pair."""
    active = [i for i, (a, b) in enumerate(base.PAIRS) if a in links and b in links]
    counts = [0]*len(base.PAIRS)
    last = [0]*len(base.PAIRS)
    codes = []
    for t, (called, _, low, _) in enumerate(trace):
        if t >= 128:
            leader, challenger = called
            alternative = counts if low else last
            other = min((i for i in active if i != leader), key=alternative.__getitem__)
            rule = "W" if low else "C"
            codes.append(rule if other != challenger else rule.lower())
        for i in called:
            counts[i] += 1
            if t >= 128:
                last[i] = t+1
    return "".join(codes)


def trial(args):
    seed, mode, feedback, span, name = args
    contest = {"Count": base.Contest, "Wait": c64.Waiting, "Local": Local}[name]
    key, summary, record, cpu = c61.trial((seed, mode, feedback, 2),
                                         through=c63.DURATIONS[span], contest=contest)
    report = c64.report_for(record, summary, mode == "hidden")
    if name == "Local":
        for arm, rec in record["records"].items():
            for j, trace in enumerate(rec["trace"]):
                report["details"][arm][j]["branches"] = branches(trace, rec["links"][j])
    return key, span, name, report, record, cpu


def compare(row, records):
    """Pair the new histories with both fixed schedules, including C64 archive rows."""
    local = records["Local"]
    row["strict"] = {}
    for name in FIXED:
        totals = c64.direct(records[name], local)
        row["strict"][name] = {a: dict(n=v["n"], control=v["Count"], local=v["Wait"])
                               for a, v in totals.items()}
        for arm in base.ARMS:
            other = records[name]["records"][arm]
            for j, trace in enumerate(local["records"][arm]["trace"]):
                baseline = other["trace"][j]
                diff = next((t+1 for t, (x, y) in enumerate(zip(trace, baseline, strict=True)) if x != y), None)
                row["Local"]["details"][arm][j]["first_"+name] = diff


def mechanism(rows):
    counts = {}
    for method in ("Wait", "Local"):
        lists = [r for row in rows.values() for r in row[method]["details"]["Adjusted"]]
        counts[method] = dict(exits=sum(len(r["exits"]) for r in lists),
                              exact=sum(r["end"] == "original" for r in lists))
    return dict(**counts, passes=counts["Local"]["exits"] < counts["Wait"]["exits"]
                and counts["Local"]["exact"] >= counts["Wait"]["exact"])


def result(cases, seeds, span):
    selected = {f"{s}-visible-{f}-2": cases[f"{s}-visible-{f}-2"][span]
                for s, f in product(seeds, ("clean", "flips"))}
    controls, versus = {}, {}
    for name in FIXED:
        # C64 computes Count minus Wait. Supply each control first and Local second.
        pairs = {k: {span: dict(Count=row[name], Wait=row["Local"], strict={
                    a: dict(Count=v["control"], Wait=v["local"]) for a, v in row["strict"][name].items()})}
                 for k, row in selected.items()}
        outcome = c64.compare_group(pairs, seeds, span)
        gates = outcome.pop("controls")
        controls[name], controls["Local"] = gates["Count"], gates["Wait"]
        versus[name] = outcome
    return dict(controls=controls, versus=versus, transitions=mechanism(selected))


def decision(cases):
    groups = {g: {s: result(cases, seeds, s) for s in c63.DURATIONS}
              for g, seeds in COHORTS.items()}
    return dict(groups=groups,
                recommend=all(v["passes"] for r in groups.values() for v in r["Long"]["versus"].values()),
                fewer_exits=all(r["Long"]["transitions"]["passes"] for r in groups.values()))


def reference(folder):
    verified = {}
    for name, digest in REFERENCE.items():
        data = (folder/(name+".json")).read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"C64 {name} checksum mismatch")
        verified[name] = json.loads(data)["cases"]
    return verified


def experiment(root, jobs):
    cases, archive, costs = {}, {}, {}
    tasks = []
    for cohort, seeds in COHORTS.items():
        methods = ("Local",) if cohort == "original" else ("Count", "Wait", "Local")
        tasks.extend(product(seeds, ("visible", "hidden"), ("clean", "flips"), c63.DURATIONS, methods))
        costs[cohort] = {m: dict.fromkeys(base.ARMS, 0.) for m in methods}
    with ProcessPoolExecutor(max_workers=jobs) as workers:
        runs = workers.map(trial, tasks)
        # Load the controls only in the parent. They cannot enter the training workers.
        prior = reference(root)
        for i, (k, span, name, report, record, cpu) in enumerate(runs):
            cohort = "original" if k in prior["summary"] else "fresh"
            cases.setdefault(k, {}).setdefault(span, {})[name] = report
            archive.setdefault(k, {}).setdefault(span, {})[name] = record
            for a, t in cpu.items():
                costs[cohort][name][a] += t
            if (i+1) % 16 == 0:
                print("Trained", i+1, "of", len(tasks), flush=True)
    for k, case in cases.items():
        for span, row in case.items():
            records = archive[k][span].copy()
            if k in prior["summary"]:
                for name in FIXED:
                    row[name] = prior["summary"][k][span][name]
                    records[name] = prior["evidence"][k][span][name]
            compare(row, records)
        for name, short in archive[k]["Short"].items():
            c63.match(short, archive[k]["Long"][name])
    return (dict(cases=cases, decision=decision(cases), reference=REFERENCE),
            dict(cases=archive, pairs=base.PAIRS, reference=REFERENCE), costs)


def main():
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    out = args.out or Path(base.next_output(67, "demoted_pairs"))
    if out.exists():
        raise FileExistsError(out)
    summary, records, costs = experiment(args.base, args.jobs)
    template = Path(__file__).with_suffix(".html.in").read_text()
    out.mkdir(parents=True)
    files = {"summary.json": base.data(summary)+"\n",
             "evidence.json": base.data(records)+"\n",
             "cpu.json": json.dumps(costs, indent=2)+"\n",
             "comparison.html": template.replace("__SUMMARY__", base.data(summary))}
    for name, text in files.items():
        (out/name).write_text(text)
    (out/"SHA256SUMS").write_text("".join(
        f"{sha256(text.encode()).hexdigest()}  {name}\n" for name, text in files.items()))
    print(summary["decision"], costs, out)


if __name__ == "__main__":
    main()
