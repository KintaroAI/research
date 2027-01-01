"""CPU audit of F609 against the independently audited F608 histories.

Use the pinned tokenizer alone. The generated IDs, token losses and two
largest logits are observations. Only the separate replay tests the model.
No writes are made to either experiment directory.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
import shutil
import sqlite3
import tempfile

from tokenizers import Tokenizer

from memory_fetch import FILES, REV, digest
from reading_audit import NAMES, archive, lines, prediction, terms
from reading_clue_check import check


# F608 docs, questions and routes, in that order.
PINS = {
    "pilot": ("87ccb661ac6b1bffca08df52c8b73813c3c0f225b96f24344e9db94c95192ca0",
              "572bbcf44dea4d1fee8d90c7e3dff23a4aded9c094afa698bdd35ffce6605a7d",
              "3f09021216cbaeac5a3d528fb695979306682cc0660de8b46e4d53ddf4805c99"),
    "run": ("01fc2b57707d41416d1391d1d2090a0e000a4b9f747efda1cbdfc63699b6a632",
            "276fdc574cfa9a5a8c03fe57d55c6a3b963ad0af9436108580e3017a9c5c8280",
            "f17ab47201bc8e362dc18560d60b99870a99e5c3d441a9f4426a834149d62ffe"),
}
WRITE = ("\n\nWrite one short sentence about the main event so I can remember this passage later. "
         "Keep the characters' names exactly as written. Use at most 22 words. "
         "Return the sentence only, with no heading.")


def sha(text):
    return sha256(text.encode()).hexdigest()


def masked(text):
    return re.sub(r"\b\w+\b", lambda m: "Alex" if m[0].casefold() in NAMES else m[0], text)


def wrapper(text):
    return "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n"


def encode(tok, text):
    ids = tok.encode(text, add_special_tokens=False).ids
    assert tok.decode(ids, skip_special_tokens=False) == text
    return ids


def extract(tokens, size):
    if size >= len(tokens):
        return tokens
    right = size // 2
    return tokens[:size - right] + (tokens[-right:] if right else [])


def newest(docs, queries, previous):
    """Extend F608's four saved hits to sixteen without changing any recorded score."""
    postings, widths = defaultdict(list), {}
    for doc in docs:
        s = doc["stamp"]
        words = terms(doc["body"])
        widths[s] = len(words)
        for word in words:
            postings[word].append(s)
    result = Counter()
    for q, saved in zip(queries, previous, strict=True):
        trace = saved["trace"]
        matched = defaultdict(list)
        for word in trace["keys"]:
            history = postings[word]
            weight = (1 + math.log((len(docs) + 1) / (len(history) + 1))) ** 2
            for s in history[-16:]:
                matched[s].append(weight)
        assert sorted(matched) == trace["candidates"]
        scores = sorted(((sum(v) / math.sqrt(max(16, widths[s])), s) for s, v in matched.items()), reverse=True)
        ids = [s for _, s in scores]
        assert ids[:4] == [h["stamp"] for h in trace["hits"]]
        s = q["stamp"]
        result.update(visited=s in ids, top=s in ids[:1], four=s in ids[:4], sixteen=s in ids[:16],
                      low_sixteen=saved["low"] and s in ids[:16])
    return dict(result)


def histories(src, split, routes):
    paths = [src / split / (key + ".jsonl") for key in ("docs", "queries", "routes")]
    assert tuple(map(digest, paths)) == PINS[split]
    docs, queries, old = map(lines, paths)
    previous = [r for r in old if r["at"] == len(docs)]
    assert {q["stamp"] for q in queries} == {d["stamp"] for d in docs if d["alt"] is not None}
    for q, prior, r in zip(queries, previous, routes, strict=True):
        assert q["i"] == prior["i"] == r["i"] and r["low"] is prior["low"]
        doc = docs[q["stamp"] - 1]
        base, alt = q["pair"][q["base"]], q["pair"][1 - q["base"]]
        pattern = r"\b" + base + r"\b"
        assert re.subn(pattern, alt, doc["body"]) == (doc["alt"], 1)
        assert masked(doc["body"]) == masked(doc["alt"])
        assert not set(q["pair"]) & set(re.findall(r"\w+", q["cue"]))
        assert r["newest"] == [h["stamp"] for h in prior["trace"]["hits"]]
        assert r["modes"]["rescore"]["candidates"] == prior["trace"]["candidates"]
        assert all(v["reads"] == prior["trace"]["reads"] for v in r["modes"].values())
    assert check(docs, queries, routes) == len(queries) * 4
    print(split, "F608 newest reconstructed beyond the four saved hits", newest(docs, queries, previous))
    return docs, queries


def directory(path, docs, info):
    vocab = {d["stamp"]: terms(d["body"]) for d in docs}
    tails = {s: set(words[-24:]) for s, words in vocab.items()}
    total, last = 0, 0
    for end, update in zip((len(docs) // 4, len(docs) // 2, len(docs)), info["writes"], strict=True):
        count = sum(math.comb(len(tails[s]), 2) for s in range(last + 1, end + 1))
        assert update == dict(previous=last, through=end, pairs=count)
        total += count
        last = end
    assert info["bytes"] == path.stat().st_size and len(info["plans"]) == 3
    for plan in info["plans"]:
        assert "SEARCH" in plan and "SCAN" not in plan and "TEMP B-TREE" not in plan
    # Stream every physical row in term order. Checking strict stamp order,
    # membership and total size proves no pair is duplicated or missing.
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "library.db"
        shutil.copyfile(path, copy)
        archive(copy, dict(enumerate(docs, 1)), vocab, False)
        with closing(sqlite3.connect(copy.as_uri() + "?mode=ro", uri=True)) as db:
            assert list(db.execute("SELECT * FROM pair_state")) == [(1, len(docs))]
            for table in ("postings", "pairs"):
                sql = f"SELECT stamp FROM {table} WHERE term=? AND frequency=?"
                plan = list(db.execute("EXPLAIN QUERY PLAN " + sql, ("a", 1)))
                assert len(plan) == 1 and "SEARCH" in plan[0][-1] and "frequency=?" in plan[0][-1]
            prev = None
            seen = 0
            for key, stamp, rank in db.execute("SELECT term,stamp,frequency FROM pairs ORDER BY term,stamp"):
                if key != prev:
                    a, b = key.split(" ")
                    assert a < b and (not prev or prev < key)
                    prev, ordinal, last = key, 0, 0
                ordinal += 1
                assert stamp > last and rank == ordinal and a in tails[stamp] and b in tails[stamp]
                last = stamp
                seen += 1
            assert seen == total
    return total


def writers(tok, docs, index, notes):
    unique = {}
    for d, row in zip(docs, index, strict=True):
        assert d["stamp"] == row["stamp"]
        assert set(row) == ({"body", "stamp", "masked", "alt"} if d["alt"] else {"body", "stamp", "masked"})
        for field, text in (("body", d["body"]), ("masked", masked(d["body"]))):
            assert row[field] == unique.setdefault(text, len(unique))
    for d, row in zip(docs, index):
        if d["alt"] is not None:
            assert row["alt"] == unique.setdefault(d["alt"], len(unique))
    for text, note in zip(unique, notes, strict=True):
        ids, end = note["ids"], note["end"]
        assert note["source"] == sha(text)
        assert note["width"] == len(encode(tok, wrapper("Passage:\n" + text + WRITE)))
        assert all(type(i) is int and 0 <= i < 151936 and i not in (151643, 151645) for i in ids)
        assert (end is None and len(ids) == 40) or (end in (151643, 151645) and len(ids) < 40)
        # Decode the actual generated pieces. Re-encoding can change their boundaries.
        assert tok.decode(ids, skip_special_tokens=False) == note["text"]


def likelihood(tok, q, row, docs, index, notes, examples, offset):
    suffix = encode(tok, masked(q["cue"]))
    assert suffix and row["suffix"] == suffix
    stamps = [item["stamp"] for item in row["modes"]["pairs"]["hits"]]
    scores = {key: [] for key in ("source", "note", "extract")}
    for s, record in zip(stamps, row["scores"], strict=True):
        body = encode(tok, masked(docs[s - 1]["body"]))
        note = notes[index[s - 1]["masked"]]["ids"]
        assert record["stamp"] == s
        assert record["examples"].keys() == record["loss"].keys() == scores.keys()
        for arm, context in zip(scores, (body, note, extract(body, len(note)))):
            assert record["examples"][arm] == offset
            example = examples[offset]
            assert example["context"] == context and example["suffix"] == suffix
            losses = example["nll"]
            assert len(losses) == len(suffix) and all(math.isfinite(x) and x >= 0 for x in losses)
            mean = sum(losses) / len(suffix)
            assert mean == record["loss"][arm]
            scores[arm].append(mean)
            offset += 1
    scores["rotate"] = [scores["note"][(i + 1) % len(stamps)] for i in range(len(stamps))]
    expected = {k: [stamps[j] for _, j in sorted((x, j) for j, x in enumerate(v))]
                for k, v in scores.items()}
    assert row["rank"] == expected, q["i"]
    return offset


def orders(q, r):
    lists = {k: [x["stamp"] for x in v["hits"]] for k, v in r["modes"].items()}
    lists.update(newest=r["newest"], exhaustive=r["exhaustive"], **r["rank"])
    ids = dict(newest=lists["newest"], lexical=lists["pairs"], raw_rank=lists["source"],
               extract_rank=lists["extract"], rotated=lists["rotate"], reopen=lists["note"],
               extract=lists["note"], compact=lists["note"], oracle=[q["stamp"]],
               oracle_note=[q["stamp"]], oracle_extract=[q["stamp"]], off=[])
    return lists, {arm: items[:1] for arm, items in ids.items()}


def question(text, present, cue, a, b):
    return "\n".join((
        "I am resuming a story. Some earlier passages may belong to other stories.",
        "Passage 1: " + text if present else "No earlier passage available.",
        "Story I am resuming: " + cue,
        "Which of the following two names was mentioned in the earlier passage of this story?",
        "A. " + a, "B. " + b, "Reply with just A or B."))


def answer(tok, q, arm, ids, docs, index, notes, logs):
    view = {"compact": "note", "oracle_note": "note", "extract": "extract",
            "oracle_extract": "extract"}.get(arm, "source")
    hit = ids == [q["stamp"]]
    versions, decisions = [], []
    for version in range(2):
        text = ""
        if ids:
            j = ids[0] - 1
            field = "alt" if hit and q["base"] != version else "body"
            text = docs[j][field]
            note = notes[index[j][field]]
            if view == "note":
                text = note["text"]
            if view == "extract":
                text = tok.decode(extract(encode(tok, text), len(note["ids"])), skip_special_tokens=False)
        counts = Counter(re.findall(r"\w+", text))
        yes, no = counts[q["pair"][version]], counts[q["pair"][1 - version]]
        probes = []
        for pair in (q["pair"], q["pair"][::-1]):
            prompt = question(text, bool(ids), q["cue"], *pair)
            pos, log = logs[sha(prompt)]
            assert log["width"] == len(encode(tok, wrapper(prompt)))
            first = prediction(log)
            assert log["answer"] == (tok.decode([first], skip_special_tokens=False) if first is not None else "")
            decisions.append(first)
            probes.append(pos)
        versions.append(dict(text=text, probes=probes, support=yes > 0, rival=no > 0,
                             copy=yes > no, width=len(encode(tok, text))))
    correct = decisions == [32, 33, 33, 32]
    copied = all(x["copy"] for x in versions)
    support = all(x["support"] for x in versions)
    if not hit:
        assert not (correct or copied) and versions[0]["probes"] == versions[1]["probes"]
    return dict(i=q["i"], ids=ids, arm=arm, hit=hit, view=view, records=versions, answer=correct,
                copy=copied, support=support, strict=correct and hit and support)


def interval(queries, wins, method, baseline):
    rng = random.Random(6092)
    blocks = [[] for _ in range(3)]
    for q in queries:
        i = q["i"]
        blocks[q["band"]].append(wins[i, method] - wins[i, baseline])
    assert all(len(b) == len(queries) // 3 for b in blocks)
    draws = sorted(sum(b[int(len(b) * rng.random())] for b in blocks for _ in b) for _ in range(5000))
    return [n / len(queries) for n in (sum(map(sum, blocks)), draws[124], draws[4875])]


def recount(tok, queries, routes, docs, index, notes, reads, logs):
    by_prompt = {log["sha"]: (j, log) for j, log in enumerate(logs)}
    saved = {(r["i"], r["arm"]): r for r in reads}
    assert len(logs) == len(by_prompt)
    assert len(saved) == len(reads) == 12 * len(queries)
    groups, ranks = defaultdict(Counter), defaultdict(Counter)
    used, wins = set(), {}
    for q, route in zip(queries, routes, strict=True):
        s = q["stamp"]
        lists, policies = orders(q, route)
        for name, stamps in lists.items():
            pos = stamps.index(s) + 1 if s in stamps else math.inf
            # 'newest' preserves only F608's first four, even in the 'sixteen' field.
            ranks[name].update(n=1, top=pos == 1, four=pos <= 4, sixteen=pos <= 16,
                               low=pos == 1 and route["low"], low_n=route["low"])
        for name, trace in route["modes"].items():
            ranks[name].update(visited=s in trace["candidates"], candidates=len(trace["candidates"]),
                               pairs=trace["pair_reads"], reads=trace["reads"], seeks=trace["lookups"],
                               extra_seeks=trace["pair_lookups"])
        for arm, ids in policies.items():
            key = q["i"], arm
            r = answer(tok, q, arm, ids, docs, index, notes, by_prompt)
            assert saved[key] == r, key
            wins[key] = r["strict"]
            a, b = r["records"]
            positions = a["probes"] + b["probes"]
            used.update(positions)
            groups[arm].update(n=1, hit=r["hit"], strict=r["strict"], copy=r["copy"], answer=r["answer"],
                               supported=r["hit"] and r["support"], unsupported=r["answer"] and not r["support"],
                               missing=sum(not v["support"] for v in (a, b)), rival=a["rival"] + b["rival"],
                               same=a["text"] == b["text"], width=a["width"] + b["width"],
                               prompts=sum(logs[j]["width"] for j in positions),
                               ties=sum(logs[j]["logits"][0] == logs[j]["logits"][1] for j in positions))
    assert used == set(range(len(logs))) and groups["off"]["answer"] == 0
    if len(queries) == 24:
        assert groups["oracle"]["strict"] >= 22
        for b in range(3):
            assert sum(wins[q["i"], "oracle"] for q in queries if q["band"] == b) >= 6
    comparisons = ("compact-newest", "compact-lexical", "reopen-lexical", "raw_rank-lexical",
                   "reopen-raw_rank", "oracle_note-oracle_extract")
    delta = {key: interval(queries, wins, *key.split("-")) for key in comparisons}
    kept = sum(wins[q["i"], "oracle"] and wins[q["i"], "oracle_note"] for q in queries)
    return dict(kept=kept, groups=dict(groups), ranking=dict(ranks), delta=delta)


def costs(tok, timing, notes, examples, logs):
    def batches(lengths, size, limit):
        pending = []
        for j in sorted(range(len(lengths)), key=lengths.__getitem__):
            assert 0 < lengths[j] <= limit
            if len(pending) == size or (len(pending) + 1) * lengths[j] > limit:
                yield pending
                pending = []
            pending.append(j)
        if pending:
            yield pending

    writers = [n["width"] for n in notes]
    produced = [len(n["ids"]) + int(n["end"] is not None) for n in notes]
    separator = len(encode(tok, "\n\n"))
    ranking = [len(e["context"]) + separator + len(e["suffix"]) - 1 for e in examples]
    readers = [log["width"] for log in logs]
    for name, lengths, size, limit in (("writer", writers, 64, 12288), ("likelihood", ranking, 24, 4608),
                                       ("reader", readers, 48, 6144)):
        groups = list(batches(lengths, size, limit))
        padded = sum(len(g) * lengths[g[-1]] for g in groups)
        tally = dict(calls=len(lengths), input=sum(lengths))
        if name == "writer":
            steps = sum(len(g) * max(produced[j] for j in g) for g in groups)
            tally.update(padded_input=padded, padded_output=steps, generated=sum(produced))
        elif name == "reader":
            tally.update(batches=len(groups), longest=max(lengths), padded=padded)
        else:
            tally.update(targets=sum(len(e["suffix"]) for e in examples), padded=padded)
        assert tally.items() <= timing[name].items(), (name, tally, timing[name])


def audit(src, root, split, tok):
    out = root / split
    timing = json.loads((out / "timing.json").read_text())
    assert timing["revision"] == REV
    assert timing["writer"] == json.loads((out / "writer.json").read_text())
    routes = lines(out / "routes.jsonl")
    docs, queries = histories(src, split, routes)
    pairs = directory(out / "library.db", docs, timing["directory"])
    index, notes, examples, reads, logs = (lines(out / (name + ".jsonl"))
                                          for name in ("index", "notes", "losses", "reads", "logits"))
    writers(tok, docs, index, notes)
    # A generated name could reappear even when no input contained it.
    named = {x["stamp"] for x in index if (t := notes[x["masked"]]["text"]) != masked(t)}
    ranked = {x["stamp"] for r in routes for x in r["scores"]}
    print(split, "masked notes containing an eligible name", len(named), "ranked", len(named & ranked))
    offset = 0
    for q, row in zip(queries, routes, strict=True):
        offset = likelihood(tok, q, row, docs, index, notes, examples, offset)
    assert offset == len(examples)
    costs(tok, timing, notes, examples, logs)
    result = recount(tok, queries, routes, docs, index, notes, reads, logs)
    assert result == json.loads((out / "scores.json").read_text())
    print(split, len(docs), "passages,", pairs, "pair postings,", len(notes), "notes,", offset,
          "likelihoods,", len(reads), "paired reads,", len(logs), "unique prompts.")
    wins = result["groups"]["compact"]["strict"]
    oracle = result["groups"]["oracle"]["strict"]
    print("Supported from selected notes", wins, "of", len(queries), "supplied wins retained",
          result["kept"], "of", oracle, "differences and intervals", result["delta"])
    if split == "run":
        lower = [result["delta"]["compact-" + k][1] for k in ("lexical", "newest")]
        print("Primary endpoint", wins >= 48 and min(lower) > 0,
              "compression threshold", oracle > 0 and result["kept"] >= 0.9 * oracle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("src", "out", "model"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--pilot", action="store_true", help="check only the pilot")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with assertions enabled")
    path = args.model / "tokenizer.json"
    assert digest(path) == FILES[path.name]
    tok = Tokenizer.from_file(str(path))
    audit(args.src, args.out, "pilot", tok)
    if not args.pilot:
        audit(args.src, args.out, "run", tok)
