"""Reconstruct the C33 runs from saved data, independently of the model."""
from collections import Counter
from functools import cache
from hashlib import sha256
from pathlib import Path
import json
import sys


def geometry(x, path, buttons):
    """Track the destination of each original index in time order."""
    for op in path:
        arr = ["0"] * 36
        if op == "C":
            if "2" in x:  # A repeated C sees no marked pixel on its second call.
                arr[buttons[x.index("2")]] = "1"
        else:
            assert op in "AB"
            for src, value in enumerate(x):
                row, col = divmod(src, 6)
                dst = 6 * col + 5 - row if op == "A" else 6 * row + 5 - col
                arr[dst] = value
        x = "".join(arr)
    return x


def apply(table, x):
    return "".join(x[i] if i < 36 else str(int(x[i - 36] == "2")) for i in table)


def check_examples(pairs, table):
    assert len(table) == 36 and all(0 <= j < 72 for j in table)
    # The fit is unambiguous when just one link per site fits every lesson.
    possible = [set(range(72)) for _ in range(36)]
    for x, y in pairs:
        for j, value in enumerate(y):
            possible[j] = {i for i in possible[j]
                           if (x[i] if i < 36 else str(int(x[i-36] == "2"))) == value}
    assert possible == [{i} for i in table]


@cache
def edits(x, y):
    if not x or not y:
        return len(x) + len(y)
    return min(1 + edits(x[1:], y), 1 + edits(x, y[1:]),
               (x[0] != y[0]) + edits(x[1:], y[1:]))


def verify(d, summary):
    buttons = d["buttons"]
    assert sorted(buttons) == list(range(36))
    code = dict(zip(d["cipher"] + "w", "ABCM"))
    assert set(code) == set("xyzw")
    seen = set()

    def check(x, probe=False):
        assert len(x) == 36 and x.count("2") == 1 and set(x) <= set("012")
        orbit = {geometry(x, path, buttons)
                 for path in ("", "A", "AA", "AAA", "B", "BA", "BAA", "BAAA")}
        key = min(orbit)
        assert key not in seen
        seen.add(key)
        if probe:
            assert len({t.index("2") for t in orbit}) == 8
        return x.index("2")

    def check_probes(tiles):
        counts = Counter(check(x, True) for x in tiles)
        assert len(counts) == 24 and set(counts.values()) == {8}

    for op in "ABC":
        assert Counter(check(x) for x in d["demos"][op]) == {i: 4 for i in range(36)}
        check_examples([(x, geometry(x, op, buttons)) for x in d["demos"][op]],
                       d["skills"][op])
    check_probes(d["check"])
    for op in ("A", "B", "C", "ABC"):
        for x in d["check"]:
            state = x
            for c in op:
                state = apply(d["skills"][c], state)
            assert state == geometry(x, op, buttons)
        assert d["before"][op] == summary["before"][op] == 192
    print(f'Seed {d["seed"]} · isolated models and supplied chain verified')
    maps = {}
    base = ["C", "AC", "BC", "ABC", "BBC"]
    for stage in ["base", "extended"]:
        ext = stage == "extended"
        raw, info = d[stage], summary[stage]
        assert raw["retest"] == info["retest"] == d["before"]
        candidates = ["AB", "BB"] if ext else ["ABC", "ACB", "BAC", "BCA", "CAB", "CBA"]
        assert candidates == raw["candidates"] == info["candidates"]
        train = ["MC"] if ext else base
        wins = [0] * len(candidates)
        cases = Counter()
        for i, (q, x, y) in enumerate(raw["lessons"]):
            route = "".join(code[s] for s in q)
            assert route in train and y == geometry(x, route.replace("M", "AB"), buttons)
            slot = i % len(candidates)
            cases[slot, route, check(x)] += 1
            c = candidates[slot]
            p = route.replace("M", c) if ext else "".join(c["xyz".index(s)] for s in q)
            wins[slot] += geometry(x, p, buttons) == y
        assert cases == {(i, r, k): 1 for i in range(len(candidates))
                         for r in train for k in range(36)}
        assert raw["wins"] == info["wins"] == wins and wins.count(max(wins)) == 1
        assert raw["pair" if ext else "choice"] == candidates[wins.index(max(wins))]
        assert raw["choice"] == d["base"]["choice"]
        print(f'  {stage} · recovered votes {wins}')
        for r in train:
            q = "".join((d["cipher"] + "w")["ABCM".index(op)] for op in r)
            rows = [(x, y) for t, x, y in raw["lessons"] if t == q]
            if r == "C":
                rows += [(x, geometry(x, r, buttons)) for x in d["demos"]["C"]]
            maps[q] = raw["tables"][q]
            check_examples(rows, maps[q])
        assert maps == raw["tables"]
        check_probes(raw["tiles"])
        new = ["MAC", "AMC"] if ext else ["BAC", "AAC"]
        assert set(raw["tests"]) == set(base + ["BAC", "AAC"] + (["MC"]+new if ext else []))
        for route, t in raw["tests"].items():
            query = t["query"]
            assert "".join(code[s] for s in query) == route
            path = route.replace("M", "AB")
            assert t["blocks"] == ["AB" if op == "M" else op for op in route]
            bad = (route.replace("M", "BB") if "M" in route else
                   "".join({"A": "B", "B": "A", "C": "C"}[op] for op in route))
            assert "".join(t["broken"]) == bad and len(path) == t["calls"]
            nearest = sorted(maps, key=lambda k: edits(k, query))[:len(path)]
            assert t["nearest"] == nearest and len(nearest) == len(path)
            scores = Counter()
            possible = 0
            assert len(t["answers"]) == 192
            for i, x in enumerate(raw["tiles"]):
                expected = geometry(x, path, buttons)
                predictions = {key: apply(table, x) for key, table in maps.items()}
                possible += expected in predictions.values()
                votes = Counter()
                for key in nearest:
                    votes[predictions[key]] += 1 / edits(query, key) if query != key else 100
                direct = votes.most_common(1)[0][0]
                guess, shuffle, flat, *rest = t["answers"][i]
                assert flat == direct and shuffle == geometry(x, bad, buttons)
                state = x
                for op in path[:-1]:
                    state = apply(d["skills"][op], state)
                scores["state"] += state == geometry(x, path[:-1], buttons)
                assert guess == apply(d["skills"]["C"], state)
                scores["learned"] += guess == expected
                scores["shuffled"] += shuffle == expected
                scores["direct"] += flat == expected
                if len(route) > 1:
                    moved = geometry(raw["tiles"][(i+1) % 192], path, buttons)
                    assert moved != expected and len(rest) == 1
                    scores["follow"] += rest[0] == moved
                    scores["unchanged"] += rest[0] == expected
            assert scores == t["scores"] == info["scores"][route]
            if route in new:
                assert scores["learned"] == scores["state"] == scores["follow"] == 192
                assert scores["shuffled"] == scores["unchanged"] == scores["direct"] == 0
                print(f'    {route} · {scores["learned"]}/192, all swaps. '
                      f'Full direct dictionary contains the target {possible}/192 times')
            if route in base + ["MC"]:
                assert scores["direct"] == 192
        assert raw["gate"] and raw["lead"] and info["gate"] and info["lead"]
    assert len(seen) == 2160
    return seen


def main(out):
    for line in (out / "SHA256SUMS").read_text().splitlines():
        h, name = line.split()
        assert sha256((out / name).read_bytes()).hexdigest() == h
    rows = json.loads((out / "evidence.json").read_text())
    summary = json.loads((out / "summary.json").read_text())
    assert [d["seed"] for d in rows] == [d["seed"] for d in summary] == [0, 1]
    a, b = [verify(d, s) for d, s in zip(rows, summary)]
    print(f"Distinct symmetry classes per seed {len(a)}, {len(b)}. Shared across seeds {len(a & b)}.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
