"""C64. At the same two pair calls, which challenger should get a turn?"""
import argparse
from array import array
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import process_time

import four_links as c34
import learned_neighbors as base
import noisy_links as c61
import noisy_practice as c63

REFERENCE = {
    "summary": "03b0578fa3fdcc27a5c65499d1902050daec396b776649f049312708ef910592",
    "evidence": "c12955bdbe42760073c415c885e0a82bd5f41894be2daf0e1e8f7342467c5161",
}
COHORTS = {"original": (3201, 3202, 6101, 6102, 6301, 6302), "fresh": (6401, 6402, 6403, 6404)}
SWITCHES = ((3202, 8, 557), (6102, 2, 555), (6302, 5, 504))  # replay only


class Waiting(base.Contest):
    """A packed last-check timestamp per surviving pair, ordered as self.cells."""
    def connect(self, inputs):
        super().connect(inputs)
        self.clock = 0
        self.last = array("H", [0])*len(self.cells)

    def choice(self):
        # self.cells is in ascending pair ID order. Ties keep the lower ID.
        return min((self.last[n], i) for n, i in enumerate(self.cells) if i != self.lead)[1]

    def choose(self, width):
        if not hasattr(self, "last"):
            return super().choose(width)
        assert width == 2
        active = [self.lead, self.choice()]
        self.clock += 1
        for n, i in enumerate(self.cells):
            if i in active:
                self.last[n] = self.clock
        return active


class Replay(Waiting):
    """Evaluator-selected exceptions. Never used by the online comparison."""
    def __init__(self, stop, once):
        super().__init__()
        self.stop = stop
        self.once = once
        self.previous = None

    def choice(self):
        history = self.clock + base.SORT
        if history >= self.stop and not self.once:
            return super().choice()
        if history == self.stop:
            assert self.previous != self.lead
            return self.previous
        self.previous = self.lead
        return base.Contest.choose(self, 2)[1]


def exits(history, final, true):
    """Elapsed steps from update that removed exact AND to next check and exact lead."""
    states = [(active[0], table) for active, table, *_ in history] + [(final[0], final[1])]
    exact = (true, "0001")
    result = []
    for t in range(base.BREAK, base.END):
        if states[t] != exact or states[t+1][0] == true:
            continue
        checked = next((u-t for u in range(t+1, base.END) if true in history[u][0]), None)
        back = next((u-t-1 for u in range(t+2, base.END+1) if states[u] == exact), None)
        result.append(dict(scene=t+1, checked=checked, back=back))
    return result


def report_for(record, summary, hidden):
    details = c63.receiver_data(record, hidden)
    if not hidden:
        layout = record["config"]["layout"]
        for arm, rec in record["records"].items():
            for j, trace in enumerate(rec["trace"]):
                target = base.INDEX[tuple(sorted([layout[j], layout[(j+1)%8]]))]
                details[arm][j]["exits"] = exits(trace, rec["snapshots"]["640"][j], target)
    return dict(summary=summary, details=details)


def direct(count, wait):
    """Compare votes at the same time, including strict votes of demoted leaders."""
    assert count["training"] == wait["training"] and count["tests"] == wait["tests"]
    assert count["config"] == wait["config"]
    rows = [list(map(int, x)) for x in count["training"]]
    checks = {}
    for arm in base.ARMS:
        a, b = [v["records"][arm] for v in (count, wait)]
        assert a["links"] == b["links"] and a["scores"] == b["scores"]
        totals = dict(n=0, Count=0, Wait=0)
        for j, (x, y) in enumerate(zip(a["trace"], b["trace"], strict=True)):
            assert x[:128] == y[:128]
            for t in range(384, 640):
                answers = [base.answers(rows[t], rows[t][24+j], [q[0][0], *q[1:]]) for q in (x[t], y[t])]
                if not any(r[1] for r in answers):
                    totals["n"] += 1
                    totals["Count"] += answers[0][0]
                    totals["Wait"] += answers[1][0]
        checks[arm] = totals
    return checks


def trial(args):
    seed, mode, feedback = args
    key = f"{seed}-{mode}-{feedback}-2"
    records, reports, cpu = {}, {}, {}
    for span, duration in c63.DURATIONS.items():
        records[span], reports[span], cpu[span] = {}, {}, {}
        for label, contest in (("Count", base.Contest), ("Wait", Waiting)):
            k, summary, evidence, timing = c61.trial((*args, 2), through=duration, contest=contest)
            assert k == key
            records[span][label] = evidence
            reports[span][label] = report_for(evidence, summary, mode == "hidden")
            cpu[span][label] = timing
        reports[span]["strict"] = direct(records[span]["Count"], records[span]["Wait"])
    for label in ("Count", "Wait"):
        c63.match(records["Short"][label], records["Long"][label])
    return key, reports, records, cpu


def lifetime(stats):
    return sum(stats[k]["errors"] for k in ("calibration", "acquire", "broken"))


def compare_group(cases, seeds, span):
    selected = {f"{s}-visible-{f}-2": cases[f"{s}-visible-{f}-2"][span]
                for s, f in product(seeds, ("clean", "flips"))}
    by_schedule = {}
    for name in ("Count", "Wait"):
        reports = {k: v[name]["summary"] for k, v in selected.items()}
        verdict = c61.decision(reports, seeds=seeds)
        verdict["lifetime"] = {
            a: all(lifetime(row["stats"]["Adjusted"]) < lifetime(row["stats"][a])
                   for row in reports.values()) for a in base.ARMS[1:]}
        by_schedule[name] = verdict

    def measures(row, method):
        stats = row[method]["summary"]["stats"]["Adjusted"]
        return [stats["broken"]["errors"], row["strict"]["Adjusted"][method],
                lifetime(stats), stats["probes"]["after"]["broken_fair"]["errors"]]

    saved = {}
    for s in seeds:
        entries = [row for k, row in selected.items() if k.startswith(str(s)+"-")]
        saved[str(s)] = [sum(measures(row, "Count")[i]-measures(row, "Wait")[i] for row in entries)
                         for i in range(4)]
    gains = dict(zip(("live", "strict", "lifetime", "fair"), map(sum, zip(*saved.values()))))
    success = min(gains.values()) > 0 and all(v[0] >= 0 for v in saved.values())
    return dict(controls=by_schedule, by_seed=saved, gains=gains, passes=success)


def decision(cases):
    groups = {g: {span: compare_group(cases, seeds, span) for span in c63.DURATIONS}
              for g, seeds in COHORTS.items()}
    return dict(groups=groups, recommend=all(x["Long"]["passes"] for x in groups.values()))


def outcome(record, rec, original, j, stop):
    layout = record["config"]["layout"]
    true = base.INDEX[tuple(sorted([layout[j], layout[(j+1)%8]]))]
    history = rec["trace"][j]
    final = rec["snapshots"]["640"][j]
    states = [[active[0], *rest] for active, *rest in history]+[final]
    exact = [s[0] == true and s[1] == "0001" for s in states]
    first_change = next((i+1 for i, (a, b) in enumerate(zip(original, history, strict=True)) if a != b), None)
    def mistakes(pairs):
        return sum(base.answers(x, x[24+j], s)[0] for row, s in pairs for x in [list(map(int, row))])
    return dict(first_change=first_change,
                same_exit=exact[stop-1] and states[stop][0] != true,
                next_check=next((t+1 for t in range(stop, 640) if true in history[t][0]), None),
                exact_after=next((t for t in range(stop, 641) if exact[t]), None),
                stable_after=1+max((t for t in range(stop, 641) if not exact[t]), default=stop-1)
                if exact[-1] else None,
                live=mistakes(zip(record["training"][stop:], states[stop:-1], strict=True)),
                fair=mistakes((x, final) for x in record["tests"]["broken_fair"]))


def diagnostics(archive):
    outcomes, replays = {}, {}
    for seed, receiver, stop in SWITCHES:
        k = f"{seed}-visible-flips-2"
        j = receiver-1
        records = archive[k]["Long"]
        old = records["Count"]
        cfg = old["config"]
        rows = list(c61.observed(seed, cfg["layout"], False, 2, through=384))
        assert base.encode(rows) == old["training"]
        config = {name: cfg[name] for name in ("flips", "fixed", "permutation")}
        same = old["records"]["Adjusted"]["trace"][j]
        variants = {a: rec["records"]["Adjusted"] for a, rec in records.items()}
        replays[k] = {}
        for action in ("Once", "Switch"):
            nets = iter([Replay(stop, action == "Once") if i == j else base.Contest() for i in range(8)])
            rec = c34.train("Adjusted", config, rows, True, contest=lambda: next(nets))
            stats, _ = base.summarize(rec, cfg, rows, {
                name: [(list(map(int, row[:24])), list(map(int, row[24:]))) for row in seq]
                for name, seq in old["tests"].items()}, False)
            assert same[:stop] == rec["trace"][j][:stop]
            replays[k][action] = dict(record=rec, stats=stats)
            variants[action] = rec
        scores = {a: outcome(old, r, same, j, stop) for a, r in variants.items()}
        outcomes[k] = dict(receiver=receiver, stop=stop, scores=scores)
    return outcomes, replays


def experiment(folder, jobs):
    prior = {}
    for name, digest in REFERENCE.items():
        data = (folder/(name+".json")).read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Wrong C63 {name}")
        prior[name] = json.loads(data)["cases"]
    cases, records = {}, {}
    cpu = {s: {n: dict.fromkeys(base.ARMS, 0.) for n in ("Count", "Wait")} for s in c63.DURATIONS}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for cohort, seeds in COHORTS.items():
            inputs = product(seeds, ("visible", "hidden"), ("clean", "flips"))
            for key, report, evidence, times in pool.map(trial, inputs):
                for span in c63.DURATIONS:
                    if cohort == "original":
                        assert evidence[span]["Count"] == prior["evidence"][key][span]
                        assert report[span]["Count"]["summary"] == prior["summary"][key][span]["summary"]
                    for name, costs in times[span].items():
                        for arm, seconds in costs.items():
                            cpu[span][name][arm] += seconds
                cases[key], records[key] = report, evidence
                print("Matched discovery, wiring and streams", key, flush=True)
    start = process_time()
    scores, extra = diagnostics(records)
    cpu["diagnostic_seconds"] = process_time()-start
    summary = dict(cases=cases, decision=decision(cases), diagnostics=scores, reference=REFERENCE)
    return summary, dict(cases=records, diagnostics=extra, pairs=base.PAIRS), cpu


def main():
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    out = args.out or Path(base.next_output(64, "waiting_pairs"))
    if out.exists():
        raise FileExistsError(out)
    results, records, cpu = experiment(args.base, args.jobs)
    template = Path(__file__).with_suffix(".html.in").read_text()
    out.mkdir(parents=True)
    files = {"summary.json": json.dumps(results, indent=2)+"\n",
             "cpu.json": json.dumps(cpu, indent=2)+"\n",
             "evidence.json": base.data(records)+"\n",
             "comparison.html": template.replace("__SUMMARY__", base.data(results))}
    for name, text in files.items():
        (out/name).write_text(text)
    (out/"SHA256SUMS").write_text("".join(
        f"{sha256(text.encode()).hexdigest()}  {name}\n" for name, text in files.items()))
    print(results["decision"], results["diagnostics"], cpu, out)


if __name__ == "__main__":
    main()
