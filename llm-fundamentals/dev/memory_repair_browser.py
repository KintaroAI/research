"""Build the offline F599 walkthrough from stored predictions and versioned schedules."""
import json
from pathlib import Path
import sys


def check(ok, where):
    if not ok:
        raise ValueError(f"Inconsistent F599 evidence at {where}")


def schedule(event):
    check(sorted(event["days"]) == [0, 1], event)
    cities = dict(zip(event["days"], event["cities"], strict=True))
    return [event["name"], cities[0], cities[1]]


def complete(flags):
    return sum(all(flags[i:i+32]) for i in range(0, len(flags), 32))


def stream(rows, events, cases, report):
    """Align visits and check the counts shown in the browser against the archive."""
    check(len(rows) == 1024 and len(cases) == 4096 and len(events) == 5120, "stream lengths")
    check(report["style"] in ("city", "day"), "prompt style")
    scores = report["scores"]
    history = [schedule(e) for e in events]
    paired, strict = ({a: [] for a in scores} for _ in range(2))
    answered, top = (dict.fromkeys(scores, 0) for _ in range(2))
    visits = [None] * len(rows)
    for i, r in enumerate(rows):
        visit = 8*r["scene"] + 4*r["q"] + 2*r["a"] + r["visit"]
        check(visit // 2 == i // 2 and visits[visit] is None, ("visit", i))
        owner = r["names"][r["gold"]]
        peak = r["refs"]["peak"]
        check(r["refs"]["literal"] == r["truth"] <= r["cutoff"], ("owner", i))
        check(peak is None or 0 <= peak <= r["cutoff"], ("lookup", i))
        check(len(r["a_words"]) == len(r["b_words"]) == 4, ("words", i))
        versions = []
        for j, c in enumerate(cases[4*i:4*i+4]):
            phase, day = divmod(j, 2)
            check((c["i"], c["phase"], c["day"]) == (i, phase, day), ("case order", i, j))
            end, truth = c["cutoff"], c["truth"]
            check(9 <= end < len(history) and end-9 <= truth <= end-8, ("schedule", i, j))
            check(set(r["names"]) == {history[end-9][0], history[end-8][0]}, ("people", i, j))
            check(history[end-9][1:] == history[end-8][:0:-1], ("opposite schedules", i, j))
            check(history[truth][0] == owner and history[truth][day+1] == c["cities"][c["gold"]],
                  ("city", i, j))
            check(c["old"] == cases[4*i]["cutoff"] and end == c["old"] + 10*phase, ("time", i, j))
            if phase:
                old = versions[day]["truth"]
                check(history[old][1:] == history[truth][:0:-1], ("exchange", i, day))
            check(c["answers"].keys() == c["refs"].keys() == scores.keys(), ("methods", i, j))
            # Several methods return the same answer. Keep one copy per case.
            reads, paths = [], {}
            for arm, answer in c["answers"].items():
                ref = c["refs"][arm]
                check((ref is None) == (answer is None), ("missing", arm, i, j))
                paths[arm] = None
                win = False
                if answer is not None:
                    check(0 <= ref <= end and answer["positions"] > 0, ("read", arm, i, j))
                    x, y = answer["logits"]
                    win = x > y if c["gold"] == 0 else y > x
                    result = [ref, x, y, answer["top"], answer["positions"]]
                    if result not in reads:
                        reads.append(result)
                    paths[arm] = reads.index(result)
                    answered[arm] += 1
                    top[arm] += answer["top"] == c["cities"][c["gold"]]
                first_ok = peak == r["truth"] or arm in ("oracle", "wide_oracle")
                if peak is None and arm.endswith("_retry"):
                    first_ok = True
                paired[arm].append(win)
                strict[arm].append(win and first_ok and ref == truth)
            versions.append(dict(end=end, truth=truth, cities=c["cities"], gold=c["gold"],
                                 paths=paths, reads=reads))
        visits[visit] = dict(cue=r["left"], query=r["query"], a=r["a_words"], b=r["b_words"],
                             owner=owner, peak=peak, truth=r["truth"], first=r["first"],
                             probs=r["probabilities"], versions=versions)
    for arm, s in scores.items():
        totals = dict(count=answered[arm], top=top[arm], rows=sum(paired[arm]), strict=sum(strict[arm]),
                      groups=complete(paired[arm]), complete=complete(strict[arm]))
        check(all(s[k] == v for k, v in totals.items()), ("scores", arm, totals))
    names = {arm: sum(v["first"][arm] == v["owner"] for v in visits)
             for arm in visits[0]["first"]}
    check(names == {arm: s["correct"] for arm, s in report["owners"].items()}, "names")
    return dict(visits=visits, history=history, scores=scores, names=names, style=report["style"],
                order=[e["days"][0] for e in events])


def build(data, page):
    root = data / "exp_00599/001_repair"

    def read(key):
        return json.loads((root / (key + ".json")).read_text())

    results = read("results")
    streams = {tag: stream(read(tag+"-rows"), read(tag+"-events"), read(tag+"-cases"),
                           results[tag]) for tag in ("known", "new")}
    template = Path(__file__).with_suffix(".html").read_text()
    payload = json.dumps(streams, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    page.mkdir(parents=True, exist_ok=True)
    path = page / "repair.html"
    path.write_text(template.replace("__STREAMS__", payload))
    print(path, path.stat().st_size, "bytes")


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
