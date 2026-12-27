"""C33. Fit local pixel links, choose wiring from endpoint rewards, then freeze."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
from random import Random

import numpy as np


BASE = ("C", "AC", "BC", "ABC", "BBC")
MAIN = ("BAC", "AAC")
LONG = ("MAC", "AMC")
CANDIDATES = ["".join(p) for p in permutations("ABC")]
MARKS = [i for i in range(36) if i // 6 not in (i % 6, 5 - i % 6)]


def fit(pairs):
    """Each output site votes between 36 copy links and 36 mark detectors."""
    x, y = [np.frombuffer("".join(rows).encode(), np.uint8).reshape(-1, 36) - 48
            for rows in zip(*pairs)]
    possible = np.concatenate((x, x == 2), axis=1)
    agreement = (possible[:, :, None] == y[:, None, :]).sum(axis=0)
    return agreement.argmax(axis=0).tolist()


def call(links, tile):
    features = tile + tile.translate(str.maketrans("012", "001"))
    return "".join(features[j] for j in links)


def execute(skills, path, tile):
    trace = []
    for p in path:
        tile = call(skills[p], tile)
        trace.append(tile)
    return trace


def decode(tokens, choice, pair=None):
    """One selected callable per opaque token. A pair expands to two frozen calls."""
    # A new symbol can enter only after both older subroutes have been frozen.
    code = dict(zip("xyz", choice))
    if pair:
        code["w"] = pair
    return [code[t] for t in tokens]


def compete(skills, lessons, candidates, decode_candidate):
    """The candidate index rotates. Only exact endpoint success earns a vote."""
    wins = [0] * len(candidates)
    for i, (tokens, tile, label) in enumerate(lessons):
        k = i % len(wins)
        path = "".join(decode_candidate(tokens, candidates[k]))
        guess = execute(skills, path, tile)[-1]
        wins[k] += int(label == guess)
    return wins


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(new[-1] + 1, row[j] + 1, row[j - 1] + (x != y)))
        row = new
    return row[-1]


def neighbors(tables, query, budget):
    return sorted(tables, key=lambda key: distance(query, key))[:budget]


def direct(tables, query, keys, tile):
    # Match calls, including exact matches. No previous answer enters the next call.
    forecasts = [call(tables[key], tile) for key in keys]
    if keys[0] == query:
        return forecasts[0]
    scores = Counter()
    for key, y in zip(keys, forecasts):
        scores[y] += 1 / distance(query, key)
    return max(scores, key=scores.get)


def transform(tile, route, buttons):
    """Simulator for teaching and evaluation only."""
    x = np.array(list(tile)).reshape(6, 6)
    for step in route:
        if step == "A":
            x = np.rot90(x, -1)
        elif step == "B":
            x = np.fliplr(x)
        elif step == "C":
            button = buttons[int(x.argmax())]
            return "0" * button + "1" + "0" * (35 - button)
        else:
            raise ValueError(step)
    return "".join(x.ravel())


class Stream:
    def __init__(self, seed):
        self.rng = Random(seed)
        self.cipher = "".join(self.rng.sample("xyz", 3))
        self.buttons = self.rng.sample(range(36), 36)
        self.seen = set()

    def encode(self, route):
        return route.translate(str.maketrans("ABCM", self.cipher + "w"))

    def tile(self, mark):
        while True:
            raw = list(self.rng.choices("01", k=36))
            raw[mark] = "2"
            tile = "".join(raw)
            if tile in self.seen:
                continue
            for path in ("", "A", "AA", "AAA", "B", "AB", "AAB", "AAAB"):
                self.seen.add(transform(tile, path, self.buttons))
            return tile

    def probes(self):
        return [self.tile(mark) for _ in range(8) for mark in MARKS]

    def lessons(self, routes, n):
        # All candidates see one of every mark and route. Shuffle the blocks.
        order = [(route, mark) for route in routes for mark in range(36)]
        self.rng.shuffle(order)
        batch = []
        for route, mark in order:
            for _ in range(n):
                tile = self.tile(mark)
                goal = transform(tile, route.replace("M", "AB"), self.buttons)
                batch.append([self.encode(route), tile, goal])
        return batch


def isolate(data):
    scores = {}
    for op in ("A", "B", "C", "ABC"):
        scores[op] = sum(execute(data["skills"], op, tile)[-1] ==
                         transform(tile, op, data["buttons"]) for tile in data["check"])
    return scores


def prepare(seed):
    stream = Stream(seed)
    skills, demos = {}, {}
    for op in "ABC":
        demos[op] = [stream.tile(i) for _ in range(4) for i in range(36)]
        skills[op] = fit([(x, transform(x, op, stream.buttons)) for x in demos[op]])
    data = dict(seed=seed, cipher=stream.cipher, buttons=stream.buttons,
                demos=demos, skills=skills, check=stream.probes())
    data["before"] = isolate(data)
    return stream, data


def measure(stream, data, stage, route):
    queries = stream.encode(route)
    blocks = decode(queries, stage["choice"], stage.get("pair"))
    path = "".join(blocks)
    if "M" in route:
        swapped = next(p for p in stage["candidates"] if p != stage["pair"])
        broken = decode(queries, stage["choice"], swapped)
    else:
        broken = decode(queries, stage["choice"].translate(str.maketrans("AB", "BA")))
    stream_tiles = stage["tiles"]
    tables = stage["tables"]
    keys = neighbors(tables, queries, len(path))
    expected = route.replace("M", "AB")
    scores = Counter()
    # Each donor has the next mark, wrapping from the last tile to the first.
    answers = []
    for tile, donor in zip(stream_tiles, stream_tiles[1:] + stream_tiles[:1]):
        target = transform(tile, expected, data["buttons"])
        changed = transform(donor, expected, data["buttons"])
        assert target != changed
        trace = execute(data["skills"], path, tile)
        guess = trace[-1]
        alt = execute(data["skills"], "".join(broken), tile)[-1]
        flat = direct(tables, queries, keys, tile)
        scores["learned"] += guess == target
        scores["shuffled"] += alt == target
        scores["direct"] += flat == target
        state = (trace[-2] if len(trace) > 1 else tile)
        scores["state"] += state == transform(tile, expected[:-1], data["buttons"])
        answers.append([guess, alt, flat])
        if len(blocks) > 1:
            replacement = execute(data["skills"], blocks[0], donor)[-1]
            intervened = execute(data["skills"], "".join(blocks[1:]), replacement)[-1]
            scores["follow"] += intervened == changed
            scores["unchanged"] += intervened == target
            answers[-1].append(intervened)
    return dict(query=queries, blocks=blocks, broken=broken, nearest=keys,
                calls=len(path), scores=dict(scores), answers=answers)


def stage_run(stream, data, extended=False):
    if extended:
        previous = data["base"]
        choice = previous["choice"]
        candidates = ["".join(previous["tests"][r]["blocks"][:2]) for r in ("ABC", "BBC")]
        lessons = stream.lessons(["MC"], len(candidates))
        wins = compete(data["skills"], lessons, candidates,
                       lambda q, p: decode(q, choice, p))
        info = dict(choice=choice, pair=candidates[wins.index(max(wins))])
        tables = previous["tables"].copy()
        familiar, challenge = ("MC",) + BASE + MAIN, LONG
    else:
        candidates = CANDIDATES
        lessons = stream.lessons(BASE, len(candidates))
        wins = compete(data["skills"], lessons, candidates, decode)
        info = dict(choice=candidates[wins.index(max(wins))])
        tables = {}
        familiar, challenge = BASE, MAIN

    # The direct control has the same isolated models and the full button labels.
    # Only complete button predictors are eligible for nearest-string retrieval.
    for route in (("MC",) if extended else BASE):
        query = stream.encode(route)
        pairs = [(x, y) for q, x, y in lessons if q == query]
        if route == "C":
            pairs.extend((x, transform(x, "C", data["buttons"])) for x in data["demos"]["C"])
        tables[query] = fit(pairs)
    info.update(tables=tables, lessons=lessons, wins=wins, candidates=candidates)
    if wins.count(max(wins)) != 1:
        info["gate"] = False
        return info
    info["tiles"] = stream.probes()
    tests = info["tests"] = {}
    for route in familiar + challenge:
        tests[route] = measure(stream, data, info, route)
    post = info["retest"] = isolate(data)
    n = len(info["tiles"])
    info["gate"] = post == data["before"] and all(
        "".join(t["blocks"]) == r.replace("M", "AB") and
        all(t["scores"].get(k, n) == n for k in ("learned", "state", "follow")) and
        t["scores"].get("unchanged", 0) == 0 for r, t in tests.items())
    info["lead"] = all(tests[r]["scores"]["learned"] >
                       max(tests[r]["scores"]["direct"], tests[r]["scores"]["shuffled"])
                       for r in challenge)
    return info


def run():
    cohort = [prepare(seed) for seed in (0, 1)]
    rows = [data for stream, data in cohort]
    if not all(min(d["before"].values()) == len(d["check"]) for d in rows):
        return rows
    for name in ("base", "extended"):
        for stream, data in cohort:
            data[name] = stage_run(stream, data, name == "extended")
        if not all(d[name]["gate"] for d in rows):
            break
    return rows


def summarize(rows):
    summary = []
    for d in rows:
        item = {k: d[k] for k in ("seed", "before", "cipher")}
        for name in ("base", "extended"):
            if name not in d:
                continue
            stage = d[name]
            report = {k: stage[k] for k in
                      ("choice", "pair", "wins", "candidates", "gate", "lead", "retest")
                      if k in stage}
            report["scores"] = {r: t["scores"] for r, t in stage.get("tests", {}).items()}
            item[name] = report
        summary.append(item)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("Choose an empty OUT directory")
    rows = run()
    summary = summarize(rows)
    from frozen_tiles_view import render
    contents = {"evidence.json": json.dumps(rows, separators=(",", ":")),
                "summary.json": json.dumps(summary, indent=2),
                "comparison.html": render(rows)}
    hashes = []
    for name, payload in contents.items():
        buf = (payload + "\n").encode()
        (out / name).write_bytes(buf)
        hashes.append(sha256(buf).hexdigest() + "  " + name)
    (out / "SHA256SUMS").write_text("\n".join(hashes) + "\n")
    print(contents["summary.json"])


if __name__ == "__main__":
    main()
