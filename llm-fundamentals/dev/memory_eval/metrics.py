"""Per-query measurements. A missing denominator is never a zero."""
from __future__ import annotations

from collections import defaultdict
import math
from statistics import mean


def normalized(s):
    return " ".join(s.casefold().split())


def score(q, ranking, response):
    """Only compute defined scores. 'answer' absent = no QA, null = abstain."""
    scores = {}
    if q.support:
        found = set(ranking).intersection(q.support)
        scores["first"] = int(bool(ranking) and ranking[0] in found)
        scores["any"] = int(bool(found))
        scores["recall"] = len(found) / len(q.support)
        scores["all"] = int(len(found) == len(q.support))
        scores["rr"] = next((1/i for i, p in enumerate(ranking, 1) if p in found), 0)
    elif q.support == ():
        scores["empty"] = int(not ranking)
    if "answer" in response and q.answers is not None:
        answer = response["answer"]
        if q.answers:
            match = int(answer is not None and normalized(answer) in map(normalized, q.answers))
            scores["em"] = match
            scores["refused"] = int(answer is None)
            if q.support:
                scores["em_all"] = scores["all"] * match
                if scores["all"]:
                    scores["em_when_all"] = match
        else:
            scores["abstained"] = int(answer is None)
    return scores


def stats(rows):
    """Macro over eligible requests, including all misses and empty rankings."""
    metrics = defaultdict(list)
    for row in rows:
        for name, value in row["scores"].items():
            metrics[name].append(value)
    scores = {key: dict(n=len(values), total=sum(values), mean=mean(values))
              for key, values in metrics.items()}
    latency = sorted(row["query_ms"] for row in rows)
    result = dict(queries=len(rows), scores=scores,
                  min_at=min(r["at"] for r in rows), max_at=max(r["at"] for r in rows),
                  overlap_checked=sum(r["zero_overlap"] is not None for r in rows),
                  missing_word_link=sum(bool(r["zero_overlap"]) for r in rows),
                  too_many_sources=sum(row["over_budget"] for row in rows),
                  p50_ms=latency[math.ceil(.50*len(rows))-1],
                  p95_ms=latency[math.ceil(.95*len(rows))-1])
    for name in ("returned_bytes", "candidates", "reads", "input_tokens", "output_tokens"):
        values = [r[name] for r in rows if name in r]
        if values:
            result[name] = dict(n=len(values), total=sum(values), mean=mean(values))
    return result


def summarize(streams, queries):
    groups = defaultdict(list)
    costs = defaultdict(list)
    for stream in streams:
        costs[stream["system"], stream["dataset"], stream["scale"]].append(stream)
    for row in queries:
        groups[row["system"], row["dataset"], row["scale"]].append(row)
    result = []
    for (system, dataset, scale), rows in groups.items():
        histories = costs[system, dataset, scale]
        subgroups = defaultdict(list)
        for row in rows:
            subgroups[row["group"]].append(row)
        result.append(dict(system=system, dataset=dataset, scale=scale, cases=len(histories),
                           records=sum(r["records"] for r in histories),
                           raw_bytes=sum(r["raw_bytes"] for r in histories),
                           write_ms=sum(r["write_ms"] for r in histories),
                           init_ms=sum(r["init_ms"] for r in histories),
                           max_file_bytes=max(r["file_bytes"] for r in histories),
                           groups={g: stats(items) for g, items in subgroups.items()},
                           **stats(rows)))
    return result
