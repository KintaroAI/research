"""Tasks 00235 and 00238. Frozen three-world forecasts, team substitutions and paired retention.

All accuracy differences are fractions. Motion rates weight recordings equally.
Text rates pool character positions, with nulls for empty subsets. The primary
readings are ball and food at +16 and exact newly printed characters at +1.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from pages_teams import bank_size, teams
from pages_train import DOMAIN, STEPS
from printed_exam import OPEN
from printed_read import BLANK, HORIZONS, WHITESPACE


SEEDS, ENDS = (1, 2), (180000, 246000)
RETURN = (240000, 246000)
BASELINES = ("copy", "frequency", "bigram")
TIMES = dict(court=(8, 16, 32), discs=(8, 16, 32), text=HORIZONS)
MARGIN = .02


def archive(path, domain, ids, references):
    """Check paired test positions and controls before comparing any outcomes."""
    with np.load(path, allow_pickle=False) as f:
        fixed = ("truth", *BASELINES, "same_page") if domain == "text" else ("eligible",)
        shared = ("origins", "episodes", *fixed)
        scored = ("model", "clear") if domain == "text" else ("held", "lost")
        data = {k: f[k] for k in (*shared, *scored)}
        if (not np.array_equal(f["recordings"], OPEN) or not np.array_equal(f["horizons"], TIMES[domain])
                or not np.array_equal(f["ids"], ids)):
            raise ValueError(f"Wrong recordings, horizons or team in {path}")
    shape = (len(OPEN), 128 if domain == "text" else 256)
    if any(data[k].shape != shape or data[k].dtype.kind not in "iu" for k in ("origins", "episodes")):
        raise ValueError(f"Wrong forecast positions in {path}")
    if domain == "text":
        full = (*shape, len(HORIZONS))
        for k in ("truth", "model", *BASELINES):
            limit = BLANK + int(k in ("model", "copy"))
            x = data[k]
            if x.shape != full or x.dtype.kind not in "iu" or (x < 0).any() or (x >= limit).any():
                raise ValueError(f"Invalid {k} character in {path}")
        origins = data["origins"][..., None]
        same = origins//16 == (origins+np.asarray(HORIZONS))//16
        if (any(data[k].shape != full or data[k].dtype != bool for k in ("clear", "same_page"))
                or not np.array_equal(same, data["same_page"]) or (data["copy"][same] != BLANK).any()
                or (data["clear"] & (data["model"] == BLANK)).any()):
            raise ValueError(f"Invalid page or legibility flags in {path}")
    else:
        full = (*shape, 1 if domain == "court" else 2, 3)
        if (any(data[k].shape != full or data[k].dtype != bool for k in ("eligible", "held", "lost"))
                or (data["held"] & data["lost"]).any()
                or ((data["held"] | data["lost"]) & ~data["eligible"]).any()):
            raise ValueError(f"Invalid object outcomes in {path}")
    ref = references.setdefault(domain, {k: data[k] for k in shared})
    if any(not np.array_equal(ref[k], data[k]) for k in shared):
        raise ValueError(f"Unpaired targets or baselines in {path}")
    return data


def motion(data):
    counts = {name: data[key].sum((1, 2)) for name, key in
              (("n", "eligible"), ("hits", "held"), ("misses", "lost"))}
    if (counts["n"] == 0).any():
        raise ValueError("Missing eligible object targets")
    rates = dict(held=counts["hits"]/counts["n"], lost=counts["misses"]/counts["n"])
    recordings = {str(r): {k: values[i].tolist() for k, values in {**counts, **rates}.items()}
                  for i, r in enumerate(OPEN)}
    return dict(recordings=recordings, **{k: v.mean(0).tolist() for k, v in rates.items()},
                **{k: v.sum(0).tolist() for k, v in counts.items()})


def rates(numerator, denominator):
    return [float(a/b) if b else None for a, b in zip(numerator, denominator, strict=True)]


def text(data, key):
    """'new' excludes targets already correct in a literal copy across a page reset."""
    truth, answer = data["truth"], data[key]
    hit = truth == answer
    other = ~np.isin(truth, WHITESPACE)
    groups = dict(all=np.ones_like(hit), new=truth != data["copy"],
                  same_page=data["same_page"], crossed_page=~data["same_page"])
    rows = {}
    for name, use in groups.items():
        def count(mask):
            return (mask & use).sum((0, 1))

        n, good, nonspace, right = use.sum((0, 1)), count(hit), count(other), count(hit & other)
        rows[name] = dict(total=n.tolist(), correct=good.tolist(), nonspace=nonspace.tolist(),
                          nonspace_correct=right.tolist(), blank=count(answer == BLANK).tolist(),
                          accuracy=rates(good, n), nonspace_accuracy=rates(right, nonspace),
                          whitespace_accuracy=rates(good-right, n-nonspace))
        if key == "model":
            clear, legible_hits = count(data["clear"]), count(data["clear"] & hit)
            rows[name].update(clear=clear.tolist(), clear_correct=legible_hits.tolist(),
                              legible=rates(clear, n), clear_accuracy=rates(legible_hits, n))
    return rows


def primary(row, domain):
    return row["text"]["all"]["accuracy"][0] if domain == "text" else row[domain]["held"][1]


def acquisition(row, baselines):
    scores = {k: v["all"]["accuracy"][0] for k, v in baselines.items()}
    score = primary(row, "text")
    return dict(score=score, gain=score-max(scores["copy"], scores["frequency"]),
                gaps={k: score-v for k, v in scores.items()})


def specialization(save):
    result = {}
    for d in DOMAIN:
        scores = {team: primary(save[team], d) for team in DOMAIN}
        identical = [t for t in DOMAIN if t != d and set(save["teams"][t]) == set(save["teams"][d])]
        gaps = {t: 0. if t in identical else scores[d]-scores[t] for t in DOMAIN if t != d}
        result[d] = dict(scores=scores, identical=identical, gaps=gaps)
    return result


def turnover(before, after, valid):
    """Pooled event counts. A lost hit can be a wrong prediction or a missing detection."""
    kept = int((before & after & valid).sum())
    lost = int((before & ~after & valid).sum())
    gained = int((~before & after & valid).sum())
    return dict(n=int(valid.sum()), initial=kept+lost, retained=kept, lost=lost, gained=gained, final=kept+gained)


def retention(before, after, old_hits, new_hits, references):
    if before["teams"]["selected"] != after["teams"]["original"]:
        raise ValueError("Retention must use the original 180k IDs")
    result = {}
    for d in DOMAIN:
        start = primary(before["selected"], d)
        fixed, selected = (primary(after[k], d) for k in ("original", "selected"))
        old = old_hits["selected"][d]
        a, b = (new_hits[k][d] for k in ("original", "selected"))
        valid = np.ones_like(old) if d == "text" else references[d]["eligible"][..., 1]
        row = dict(start=start, original=fixed, selected=selected, weight_change=fixed-start,
                   selection_change=selected-fixed, total_change=selected-start,
                   original_turnover=turnover(old, a, valid), selected_turnover=turnover(old, b, valid),
                   selection_turnover=turnover(a, b, valid))
        if d == "text":
            other = ~np.isin(references[d]["truth"][..., 0], WHITESPACE)
            row["nonspace"] = dict(original=turnover(old, a, other), selected=turnover(old, b, other))
        result[d] = row
    return result


def run(folder, saves, references):
    size = bank_size(folder)
    by_save, memory = {}, {}
    for tick in saves:
        chosen = teams(folder, tick)
        labels = {"selected"}
        if tick == 180000:
            labels.update(DOMAIN)
        if tick in RETURN:
            labels.add("original")
        if set(chosen) != labels or any(len(x) != 3 or len(set(x)) != 3 or min(x) < 0 or max(x) >= size
                                        for x in chosen.values()):
            raise ValueError(f"Wrong forecast teams at {folder} {tick}")
        row, hits = dict(teams=chosen), {}
        for label, ids in chosen.items():
            row[label], hits[label] = {}, {}
            for d in DOMAIN:
                data = archive(folder / f"forecast_{tick}_{label}_{d}.npz", d, ids, references)
                if d == "text":
                    row[label][d] = text(data, "model")
                    hits[label][d] = data["model"][..., 0] == data["truth"][..., 0]
                else:
                    row[label][d] = motion(data)
                    hits[label][d] = data["held"][..., 1]
        by_save[str(tick)] = row
        if tick == 180000:
            before, old_hits = row, hits
        elif tick in RETURN:
            memory[str(tick)] = retention(before, row, old_hits, hits, references)
    baselines = {k: text(references["text"], k) for k in BASELINES}
    return dict(by_save=by_save, acquisition=acquisition(before["selected"], baselines),
                specialization=specialization(before), retention=memory)


def checks(runs, end):
    acquired = all(r["acquisition"]["gain"] >= MARGIN for r in runs.values())
    special = {d: all(min(r["specialization"][d]["gaps"].values()) >= MARGIN for r in runs.values())
               for d in DOMAIN}
    decline = {}
    for team, measure in (("selected", "total_change"), ("original", "weight_change")):
        decline[team] = (all(r["retention"]["240000"]["text"][measure] <= -MARGIN for r in runs.values())
                         if acquired and end == 246000 else None)
    return dict(text_acquired=acquired, specialization=special, text_decline=decline)


def report(summary):
    for k, rows in summary["baselines"].items():
        print("Text", k, "whole alphabet and nonspace rates", rows["all"]["accuracy"],
              rows["all"]["nonspace_accuracy"])
    for name, row in summary["runs"].items():
        print(name, "selected scores (%) for ball +16, food +16, text +1")
        for tick, saved in row["by_save"].items():
            print(" ", tick, *(round(100*primary(saved["selected"], d), 3) for d in DOMAIN))
        print("  Text at 180k", row["acquisition"])
        for d, test in row["specialization"].items():
            print(" ", d, "own team minus alternatives", test["gaps"])
        for tick, current in row["retention"].items():
            for d, result in current.items():
                print(" ", tick, d, "change in points from weights, selection and total",
                      *(round(100*result[k], 3) for k in ("weight_change", "selection_change", "total_change")))
    print("Two-seed decisions (null if unresolved)", summary["checks"])


def tables(out, end):
    saves = [t for t in STEPS if t <= end]
    references, runs = {}, {}
    if len({bank_size(out / f"Pages_s{seed}") for seed in SEEDS}) != 1:
        raise ValueError("Mismatched predictor bank sizes across seeds")
    for seed in SEEDS:
        name = f"Pages_s{seed}"
        runs[name] = run(out / name, saves, references)
    baselines = {k: text(references["text"], k) for k in BASELINES}
    summary = dict(end=end, saves=saves, recordings=list(OPEN), horizons=TIMES,
                   runs=runs, baselines=baselines, checks=checks(runs, end))
    report(summary)
    path = out / f"summary_{end}.json"
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--end", type=int, choices=ENDS, default=246000)
    tables(**vars(parser.parse_args()))
