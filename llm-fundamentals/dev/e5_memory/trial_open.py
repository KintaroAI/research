"""F621 matched CPU sweep, original search, complete-table replay and paired outcomes.

Run from dev with E5_CACHE, ROUTE_MODELS and REPAIR_MODELS set. The saved
open/PANEL.jsonl rows share one question identity and contain every arm.
Addresses start at 1. Window IDs refer to original positions starting at 0,
and top_groups are zero-based octet positions in the common similarity order.
open/histories.jsonl bills each snapshot once, including trailing observations.
Only open.json marks the full set of checks complete.
"""
from collections import defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import runpy
from statistics import mean, median
import sys
from time import perf_counter

import numpy as np
import torch

from memory_eval import example
from memory_eval.metrics import score, stats
from memory_eval.run import elapsed, no_overlap, query
from recsa_partition import levels
from .audit import load, require, save
from .flat import cache, dot
from .geometry import PIN
from .inputs import damaged
from .model import digest
from .pairs import select
from .repair import ARMS, builders
from .routing import search
from .verify_flat import COPY_DIGEST, DIGESTS, cases, check, result
from .verify_octets import lookup, report
from .verify_route import READS, STAGES, SYSTEMS, descend


# Preserve F619's loss partition, 20k paired question bootstrap and stage checks.
prior = runpy.run_path(str(Path(__file__).resolve().parents[2]/"00619-e5-routing/analysis.py"))
REFS = ("A", "C")


def emit(stream, item):
    print(json.dumps(item, separators=(",", ":"), allow_nan=False), file=stream)


def rotated(offset, merges):
    arms = tuple(merges)
    i = offset % len(arms)
    return arms[i:] + arms[:i]


class History:
    """Only observed records enter this object. The builders receive no question."""
    refs = REFS
    mean_pairs = ("A",)
    widths = {}

    def check_layers(self):
        for i, ref in enumerate(("C", "C", "A")):
            require(np.array_equal(self.stacks["H"][i], self.stacks[ref][i]),
                    ("hybrid construction", i))

    def check_selections(self, traces, visits, cue):
        require(traces["A"]["top_groups"] == traces["H"]["top_groups"], "hybrid choices")

    def __init__(self, bank, merges):
        self.bank, self.merges = bank, merges
        self.pieces, self.billing = [], []

    def advance(self, records, at, offset):
        if len(self.pieces) == at:
            return
        start = perf_counter()
        self.pieces.extend(self.bank.get(text) for text in records[len(self.pieces):at])
        self.keys = np.concatenate(self.pieces)
        self.owners = np.repeat(np.arange(1, at+1), list(map(len, self.pieces)))
        prepare_ms = elapsed(start)
        n = len(self.keys)
        start = perf_counter()
        self.order = levels(self.keys, "Group", 610, order_only=True)[1] if n > 1 else np.arange(n)
        self.first = [np.minimum.reduceat(self.order, np.arange(0, n, w)) for w in (2, 4, 8)]
        ordered = self.keys[self.order]
        order_ms = elapsed(start)
        require(np.array_equal(np.sort(self.order), np.arange(n)), "F444 permutation")
        self.stacks, costs = {}, {}
        for arm in rotated(offset, self.merges):
            start = perf_counter()
            self.stacks[arm] = self.merges[arm](ordered)
            costs[arm] = elapsed(start)
            require(np.array_equal(ordered, self.keys[self.order]), (arm, "mutated leaf"))
        for arm, stack in self.stacks.items():
            require(len(stack) == 3, (arm, "depth"))
            for w, x in zip((2, 4, 8), stack):
                dtype = np.float64 if arm in self.mean_pairs and w == 2 else np.float32
                require(x.shape == ((n+w-1)//w, 768) and x.dtype == dtype
                        and np.all(np.abs(np.linalg.norm(x, axis=1)-1.) < 1.e-5),
                        (arm, w, "shape, dtype or norm"))
                if n % w == 1:
                    require(np.array_equal(x[-1], ordered[-1]), (arm, w, "changed singleton"))
        self.check_layers()
        self.billing.append(dict(at=at, windows=n, prepare_ms=prepare_ms,
                                 order_ms=order_ms, build_ms=costs))

    def ask(self, question, k):
        cue, = self.bank.get(question, True)
        return search(self.keys, self.order, self.owners, self.stacks[self.active],
                      self.first, cue, k, 1, widths=self.widths.get(self.active))


def replay(history, text, responses, support, singleton=False):
    """Sort full levels independently, checking ranks, comparisons and beam identity."""
    cue, = history.bank.get(text, True)
    dots = np.einsum("ij,j->i", history.keys, cue, dtype=np.float64)
    order, owners = history.order.tolist(), history.owners.tolist()

    def winners(indices):
        best = {}
        for i in indices:
            address = owners[i]
            best[address] = max(dots[i], best.get(address, -math.inf))
        # Keep every tied winner for each address, including sources outside the top four.
        tied = {i for i in indices if dots[i] == best[owners[i]]}
        return sorted(best, key=lambda p: (-best[p], p))[:4], tied

    flat, full = winners(range(len(order)))
    visits, traces, tied = {}, {}, {}
    for arm, stack in history.stacks.items():
        widths = history.widths.get(arm, (32,16,8))
        stages, detail = descend(order, stack, cue, 1, widths)
        ranked, tied[arm] = winners(stages[-1])
        require(len(order) > 16 or ranked == flat, (arm, "full opening"))
        check(responses[arm], dict(ranking=ranked, reads=sum(detail[k] for k in READS),
                                   candidates=detail["leaf_reads"]), (arm, "replay"))
        selected = select(dot(stack[2], cue), history.first[2], widths[0])
        require({i for g in selected for i in order[8*g:8*g+8]} == stages[0],
                (arm, "top selection"))
        detail.update(top_groups=sorted(selected.tolist()), windows=sorted(stages[-1]))
        if singleton:
            margins = [float(scores[-1] - scores[:-1].max())
                       for scores in (dot(x, cue) for x in stack)]
            detail["singleton"] = dict(window=order[-1], address=owners[order[-1]],
                    relevant=owners[order[-1]] in support, margins=margins,
                    opened=[order[-1] in s for s in stages])
        visits[arm], traces[arm] = stages, detail
    history.check_selections(traces, visits, cue)
    second = history.refs[1]
    for arm, detail in traces.items():
        for stage, ids in zip(STAGES, visits[arm]):
            for prefix, subset in (("", ids), ("full_", ids & full),
                                   ("best_", ids & tied["A"]), (f"best_{second}_", ids & tied[second])):
                detail[prefix+stage] = sorted({owners[i] for i in subset})
    return traces


def evaluate(history, q, records, offset, copy, primary, swapped=None):
    """Run all timed searches first. Scoring, complete scans and wrong cues are diagnostics."""
    answers = {}
    for arm in rotated(offset, history.merges):
        history.active = arm
        answers[arm] = query(history, q, records, 4, False, example.answer if copy else None)
    traces = replay(history, q.text, answers, q.support, primary and len(history.order)%8 == 1)
    common = dict(group=q.group, at=q.at, support=list(q.support), over_budget=len(q.support)>4,
                  zero_overlap=no_overlap(q, records))
    for arm, r in answers.items():
        r["scores"] = score(q, r["ranking"], r)
        expected = result(q, records, r["ranking"], r["reads"], copy)
        expected["candidates"] = traces[arm]["leaf_reads"]
        check({**common, **r}, expected, (arm, "score or evidence"))
    if swapped is not None:
        wrong = {}
        for arm in history.merges:
            history.active = arm
            wrong[arm] = history.ask(swapped, 4)
            answers[arm]["swapped"] = wrong[arm]
        replay(history, swapped, wrong, q.support)
    return common, answers, traces


def support_slices(rows, eligible):
    buckets = defaultdict(list)
    for i in eligible:
        n = len(rows[i]["support"])
        buckets[str(n) if n <= 4 else "over"].append(i)
        buckets["single" if n == 1 else "multi"].append(i)
    return buckets


def singleton_summary(rows, traces):
    cases = {i:t["singleton"] for i,t in enumerate(traces) if "singleton" in t}
    relevant = [i for i,r in cases.items() if r["relevant"]]
    summary = dict(n=len(cases), supported=sum(bool(rows[i]["support"]) for i in cases),
                   complete=sum(rows[i]["scores"].get("all", 0) for i in cases),
                   relevant=len(relevant))
    levels = {}
    for i, name in enumerate(("pair", "quartet", "top")):
        margins = [r["margins"][i] for r in cases.values()]
        levels[name] = dict(won=sum(m > 0 for m in margins), median_margin=median(margins),
                            irrelevant_won=sum(r["margins"][i] > 0 and not r["relevant"]
                                               for r in cases.values()),
                            opened=sum(r["opened"][2-i] for r in cases.values()),
                            relevant_opened=sum(cases[k]["opened"][2-i] for k in relevant))
    return dict(**summary, **levels["top"], levels=levels, visited=levels["pair"]["opened"])


def summarize(group, entries, bills, copy, refs=REFS, widths=None):
    """One group per panel/dataset/scale. Work includes unsupported requests."""
    rows = {a:[{**e["common"], **e["arms"][a]} for e in entries] for a in entries[0]["arms"]}
    traces = {a:[e["arms"][a]["trace"] for e in entries] for a in entries[0]["arms"]}
    keys = list(range(len(entries)))
    eligible = [i for i in keys if rows["A"][i]["support"]]
    by = support_slices(rows["A"], eligible)
    primary = group[0] == "longmemeval"
    task = dict(dataset=group[0], scale=group[1], n=len(eligible), queries=len(keys),
                missing=len(keys)-len(eligible), over_budget=len(by["over"]),
                snapshots=len(bills), arms={})
    if primary:
        require((len(keys),len(eligible),len(bills),len(by["over"]),len(by["single"]),
                 len(by["multi"])) == (500,470,500,14,170,300), "LongMemEval eligibility")
    for arm in rows:
        table, stages = rows[arm], traces[arm]
        capacity = tuple(2*w for w in widths[arm]) if widths else (64,32,16)
        prior["verify_stages"](arm, dict(enumerate(table)), rows["A"], stages, traces["A"], capacity)

        def compare(subset, ci=False):
            return {ref:prior["compare"](subset, rows[ref], table, stages, ci) for ref in refs}

        costs = stats(table)
        result = {s:costs["scores"][s]["total"] for s in ("all","any","first")}
        result.update({s:sum(t[s] for t in stages) for s in READS})
        result.update(vs=compare(eligible, primary), reads=costs["reads"]["total"],
                candidates=costs["candidates"]["total"], p50_ms=costs["p50_ms"],
                p95_ms=costs["p95_ms"], mean_returned_bytes=costs["returned_bytes"]["mean"],
                mean_build_ms=mean(b["build_ms"][arm] for b in bills),
                mean_prepare_ms=mean(b["prepare_ms"] for b in bills),
                mean_order_ms=mean(b["order_ms"] for b in bills),
                empty_on_missing=sum(r["scores"].get("empty", 0) for r in table),
                underfilled=sum(len(r["ranking"])<4 for r in table))
        result["mean_total_build_ms"] = sum(result[k] for k in
                                             ("mean_prepare_ms","mean_order_ms","mean_build_ms"))
        require(sum(result[k] for k in READS) == result["reads"] and
                result["leaf_reads"] == result["candidates"], (group, arm, "work"))
        for subset in ("single", "multi"):
            result[subset] = sum(table[i]["scores"]["all"] for i in by[subset])
        result["survival"] = {prefix+s:sum(set(table[i]["support"]) <= set(stages[i][src+s])
                                     for i in eligible) for s in STAGES for prefix,src in
                                     (("", ""), ("full_", "full_"), ("best_A_", "best_"),
                                      (f"best_{refs[1]}_", f"best_{refs[1]}_"))}
        if copy:
            result.update({s:costs["scores"][s]["total"] for s in ("em","em_all")})
        if primary:
            result["by_support"] = {name:compare(subset) for name,subset in by.items()}
            result["singleton"] = singleton_summary(table, stages)
            result["by_tail"] = {str(size):compare([i for i in eligible
                                    if stages[i]["n_windows"]%8 == size]) for size in range(8)}
        task["arms"][arm] = result
    return task


def sweep(panel, sources, folder, previous, bank, merges, histories):
    info = report(previous/panel, SYSTEMS.values())
    old = lookup(previous/panel)
    visits = lookup(previous/panel, "visited.jsonl")
    altered = {c.id:w for c,w in damaged(sources)} if panel == "fixed" else {}
    groups, billing, inputs = defaultdict(list), defaultdict(list), []
    total = 0
    with (folder/f"{panel}.jsonl").open("x") as stream:
        for ds,scale,case in cases(panel, sources):
            inputs.append([ds, scale, case.digest()])
            meta = dict(dataset=ds, scale=scale, case=case.id)
            history = History(bank, merges)
            for i,q in enumerate(case.queries, 1):
                history.advance(case.records, q.at, total)
                common, answers, traces = evaluate(history, q, case.records, total,
                        panel == "copy", ds == "longmemeval",
                        altered.pop(case.id) if panel == "fixed" else None)
                for a in REFS:
                    key = (SYSTEMS[a],ds,scale,case.id,i)
                    row, trace = old.pop(key), visits.pop(key)
                    check(row, dict(**common, **{k:v for k,v in answers[a].items()
                          if k not in ("retrieval_ms","query_ms","swapped")}), key)
                    check(trace, {k:traces[a][k] for k in (*READS,"n_windows",*prior["FIELDS"])}, key)
                for a in ARMS:
                    answers[a]["trace"] = traces[a]
                entry = dict(**meta, index=i, common=common, arms=answers)
                emit(stream, entry)
                groups[ds, scale].append(entry)
                total += 1
            history.advance(case.records, len(case.records), total)
            billing[ds,scale].extend(history.billing)
            emit(histories, dict(panel=panel, **meta, snapshots=history.billing))
            if len(inputs) % 500 == 0:
                print(panel, len(inputs), "histories,", total, "queries verified", flush=True)
    source = sha256(json.dumps(inputs, separators=(",", ":")).encode()).hexdigest()
    require(source == DIGESTS[panel] and len(inputs) == info["cases"] and not altered,
            (panel, "source digest or coverage"))
    require(not any(k[0] in (SYSTEMS["A"],SYSTEMS["C"]) for k in (*old,*visits)),
            (panel, "unmatched F619 controls"))
    print(panel, "verified", len(inputs), "histories,", total*len(ARMS), "rankings", flush=True)
    damage = {}
    if panel == "fixed":
        for a in ARMS:
            counts, swaps = {}, []
            for (_,scale), entries in groups.items():
                count = dict(n=0, intact=0, damaged=0, gained=0, lost=0)
                for e in entries:
                    support = e["common"]["support"]
                    r = e["arms"][a]
                    wrong = r["swapped"]["ranking"]
                    good, bad = support[0] in r["ranking"], support[0] in wrong
                    for k,v in zip(count, (1,good,bad,good and not bad,bad and not good)):
                        count[k] += int(v)
                    swaps.append(dict(case=e["case"], at=scale, support=support,
                                      ranking=r["ranking"], swapped=wrong))
                counts[str(scale)] = count
            require(len(swaps) == 116, (a, "fixed rotation coverage"))
            if a in REFS:
                before = load(previous/f"{a}_swaps.json")
                require(counts == before["counts"] and {r["case"]:r for r in swaps} ==
                        {r["case"]:r for r in before["cases"]}, (a, "rotated NoLiMa"))
            damage[a] = counts
    return [summarize(g, values, billing[g], panel == "copy") for g,values in groups.items()], damage


def run(sources, out):
    previous = Path(os.environ["ROUTE_MODELS"])
    require(Path(os.environ["REPAIR_MODELS"]).resolve() == out.resolve() and
            previous.resolve() != out.resolve(), "output directory")
    require(not (out/"open.json").exists(), "existing evaluation")
    for name in ("replay.json","public/visited.jsonl"):
        require(digest(previous/name) == PIN[name], ("F619 revision", name))
    check(load(Path(os.environ["E5_CACHE"])/"meta.json"),
          dict(files=load(previous/"replay.json")["short"]), "F619 input vectors")
    reader = Path(example.__file__)
    require(sha256(reader.name.encode()+b"\0"+sha256(reader.read_bytes()).digest()).hexdigest()
            == COPY_DIGEST, "copy reader")
    torch.set_num_threads(1)
    bank, merges = cache(os.environ["E5_CACHE"]), builders()
    require(tuple(merges) == ARMS, "missing method")
    folder = out/"open"
    folder.mkdir()
    panels = {}
    with (folder/"histories.jsonl").open("x") as logs:
        for panel in DIGESTS:
            panels[panel], swaps = sweep(panel, sources, folder, previous, bank, merges, logs)
            if panel == "fixed":
                damage = swaps
    primary, = (p for p in panels["public"] if p["dataset"] == "longmemeval")
    for a,expected in (("A",(388,454,119168,0)), ("C",(379,453,118699,64))):
        r = primary["arms"][a]
        require((r["all"],r["any"],r["reads"],r["singleton"]["won"]) == expected,
                (a, "F619 reference"))
    for a,r in primary["arms"].items():
        check(r["singleton"], dict(n=64, supported=58, relevant=1), (a, "singleton coverage"))
        r["met_open_target"] = r["all"] >= 390 and r["reads"] < 133692
    save(out/"open.json", dict(primary=primary, panels=panels, damage=damage, digests=DIGESTS,
            k=4, bootstrap=dict(seed=617, draws=20000, unit="paired supported questions, net count")))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python -m e5_memory.trial_open SOURCES OUT")
    run(*map(Path, sys.argv[1:]))
