"""F608 CPU audit. Run with F413, TinyStories_all_data and F608 output paths.

Reconstruct both histories from open shards and search each visible prefix
in memory. Treat the two largest logits and token widths as measurements.
The separate GPU replay checks those observations.
"""
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from heapq import nlargest
import json
import math
from pathlib import Path
import random
import re
import sqlite3
import sys

SOURCE = "d7e9b2a543c9417c6c259938077df789be5b73ba4300d09b8d822f31694fe87e"
NAMES = set("lily lucy tom sam ben max mia amy tim bob anna emma sara rose jack john".split())
STOP = NAMES | set("""
the and was were for are has had have his her him with from when that this there their them
then than they into you your who what which how why she its but our out one very about
just all too only could can would should will did does not once upon time little day
said went some any where like every again now get over also until saw asked other many
""".split())


def checked(path, digest):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == digest, path
    return json.loads(raw)


def lines(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def sources(src, corpus):
    meta = checked(src / "source.json", SOURCE)
    index = checked(src / "rows.json", meta["rows"])
    assert len(index["names"]) == 216 and len(index["fill"]) == 24002
    texts = {}
    for shard in range(42, 46):
        name = f"data{shard}.json"
        stories = checked(corpus / name, meta["shards"][name])
        for row in index["names"] + index["fill"]:
            if row["shard"] == name:
                text = stories[row["index"]]["story"].strip()
                key = sha256(" ".join(text.casefold().split()).encode()).hexdigest()
                assert key == row["doc"] and key not in texts
                texts[key] = text
        del stories
    assert len(texts) == 24218
    return index, texts


def cuts(text):
    options = []
    for m in re.finditer(r"""[.!?]+["’']?\s+""", text):
        left, right = text[:m.end()].rstrip(), text[m.end():].rstrip()
        n = len(right.split())
        if n >= 24 and len(left.split()) >= 24:
            options.append((abs(n - 50), left, right))
    return [(a, b) for _, a, b in sorted(options, key=lambda x: x[0])]


def panel(index, texts, pilot, docs, queries):
    size = 512 if pilot else 16384
    assert len(docs) == size and len(queries) == (24 if pilot else 192)
    assert [q["i"] for q in queries] == [i for i in range(216) if (i % 72 < 8) == pilot]
    background = [r["doc"] for j, r in enumerate(index["fill"]) if (j % 8 == 0) == pilot]
    # Check the foil assignment in order of increasing demand. Examine every
    # eligible boundary directly, keeping one exact occurrence of just one name.
    demand = Counter(tuple(q["pair"]) for q in queries)
    pool, used = defaultdict(list), set()
    for pair in sorted(demand, key=demand.get):
        pattern = re.compile(r"\b(" + "|".join(pair) + r")\b", re.I)
        for doc in background:
            if doc in used or not pattern.search(texts[doc]):
                continue
            for body, _ in cuts(texts[doc]):
                hits = pattern.findall(body)
                if len(hits) == 1 and hits[0] in pair and len(pool[hits[0]]) < demand[pair]:
                    pool[hits[0]].append((doc, body))
                    used.add(doc)
                    break
            if all(len(pool[name]) == demand[pair] for name in pair):
                break
    assert len(used) == 2 * len(queries)
    rng = random.Random(6080 + int(pilot))
    order = []
    for q in queries:
        i = q["i"]
        row = index["names"][i]
        pair, label = row["pair"], f"group-{i}"
        assert q["pair"] == pair and q["base"] == rng.randrange(2) and q["label"] == label
        assert q["gap"] == row["gap"] and q["band"] == (row["gap"] - 96) // 64 == i // 72
        text = texts[row["doc"]]
        pattern = re.compile(r"\b(" + "|".join(pair) + r")\b", re.I)
        mentions = list(pattern.finditer(text))[:2]
        assert [m.start() for m in mentions] == [row["first"], row["target"]]
        assert [m.group() for m in mentions] == [pair[row["original"]]] * 2
        body, cue = next((l, r) for l, r in cuts(text[:row["target"]]) if not pattern.search(r))
        assert q["cue"] == cue and pattern.findall(body) == [pair[row["original"]]]
        base, alt = (pattern.sub(pair[v], body) for v in (q["base"], 1 - q["base"]))
        assert docs[q["stamp"]] == dict(stamp=q["stamp"], doc=row["doc"], label=label, body=base, alt=alt)
        order.append(row["doc"])
        for stamp, name in zip(q["foils"], pair, strict=True):
            doc, body = pool[name].pop(0)
            assert docs[stamp] == dict(stamp=stamp, doc=doc, label=label, body=body, alt=None)
            order.append(doc)
    fillers = {doc: options[0][0] for doc in background if doc not in used and (options := cuts(texts[doc]))}
    tail = list(fillers)
    rng.shuffle(tail)
    n = size // 4 - len(order) - 1
    order.extend(tail[:n])
    rng.shuffle(order)
    order.extend(tail[n:n + size - len(order)])
    for s, doc in enumerate(order, 1):
        assert docs[s]["stamp"] == s and docs[s]["doc"] == doc
        if doc in fillers:
            assert docs[s] == dict(stamp=s, doc=doc, label="", body=fillers[doc], alt=None)


def terms(text, limit=192):
    words = []
    for w in re.findall("[a-z]+", text.casefold()):
        if 3 <= len(w) <= 48 and w not in STOP:
            words.append(w[:-1] if len(w) >= 5 and re.search("[^siu]s$", w) else w)
    return list(dict.fromkeys(words))[:limit]


def archive(path, docs, vocab, alternate):
    # Audit the entire persisted index, including postings no query ever used.
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        (version, ignored), = db.execute("SELECT * FROM configuration")
        assert version == 1 and json.loads(ignored) == sorted(NAMES)
        seen = Counter()
        rows = db.execute("SELECT stamp,label,body,width FROM events ORDER BY stamp")
        for row, (s, d) in zip(rows, docs.items(), strict=True):
            text = d["alt"] if alternate and d["alt"] else d["body"]
            assert row == (s, d["label"], text, len(vocab[s]))
            assert terms(text) == vocab[s]
            seen.update(vocab[s])
        postings = db.execute("SELECT term,stamp,frequency,width FROM postings ORDER BY term DESC,stamp DESC")
        for word, stamp, freq, width in postings:
            assert word in vocab[stamp] and width == len(vocab[stamp]) and seen[word] == freq
            seen[word] -= 1
        assert not +seen


def route(q, at, postings, vocab, docs):
    cue = terms(q["cue"], 96)
    count = {w: len(postings[w]) for w in cue if postings[w]}
    ordered = sorted(count, key=lambda w: (count[w], w))
    chosen = ordered[:12]
    weights = {w: (math.log((at + 1) / (n + 1)) + 1) ** 2 for w, n in count.items()}
    source = q["stamp"]
    group = [source, *q["foils"]]
    visited, full = defaultdict(list), defaultdict(list)
    for w in ordered:
        for s in postings[w]:
            full[s].append(w)
        if w in chosen:
            for s in postings[w][-16:]:
                visited[s].append(w)

    def best(matches):
        return nlargest(4, ((sum(weights[w] for w in words) / math.sqrt(max(16, len(vocab[s]))), s)
                            for s, words in matches.items()))

    def trace(matches, reads):
        hits = [dict(stamp=s, matched=matches[s], score=v) for v, s in best(matches)]
        return dict(at=at, lookups=len(cue), frequencies=count, keys=chosen, reads=reads,
                    candidates=sorted(matches), hits=hits)

    reads = sum(map(len, visited.values()))
    assert reads <= 192 and max(group) < at
    hint = {s: [w for w in chosen if w in vocab[s]] for s in group}
    def long_words(text):
        return set(re.findall("[a-z]{5,}", text.casefold())) - NAMES
    return dict(i=q["i"], at=at, trace=trace(visited, reads), exhaustive=[s for v, s in best(full)],
                hint=trace({s: v for s, v in hint.items() if v}, 3),
                low=long_words(q["cue"]).isdisjoint(long_words(docs[source]["body"])),
                shared=source in full, selected=bool(hint[source]))


def prediction(log):
    first, second = log["ids"]
    hi, lo = log["logits"]
    assert type(log["width"]) is int and log["width"] > 0
    assert type(first) is type(second) is int and first != second
    assert 0 <= first < 151936 and 0 <= second < 151936
    assert math.isfinite(hi) and math.isfinite(lo) and hi >= lo
    assert (log["a"], log["b"]) == (32, 33)
    if hi == lo or first in (32, 33):
        assert log["answer"] == ("" if hi == lo else "AB"[first - 32])
    else:
        assert isinstance(log["answer"], str) and log["answer"] not in ("A", "B")
    return first if hi > lo else None


def prompt(passages, cue, pair):
    evidence = [f"Passage {j}: {p}" for j, p in enumerate(passages, 1)]
    text = "\n".join(["I am resuming a story. Some earlier passages may belong to other stories.",
                      *(evidence or ["No earlier passage available."]),
                      "Story I am resuming: " + cue,
                      "Which of the following two names was mentioned in the earlier passage of this story?",
                      "A. " + pair[0], "B. " + pair[1], "Reply with just A or B."])
    return sha256(text.encode()).hexdigest()


def verify_read(row, q, ids, docs, logs):
    source, pair = q["stamp"], q["pair"]
    assert row["ids"] == ids and all(1 <= s <= row["at"] for s in ids)
    assert len(row["probes"]) == 4
    hit = source in ids
    correct, copied = [], []
    for version in (0, 1):
        texts = [docs[s]["body"] for s in ids]
        if hit and q["base"] != version:
            texts[ids.index(source)] = docs[source]["alt"]
        counts = Counter(re.findall(r"\w+", "\n".join(texts)))
        copied.append(counts[pair[version]] > counts[pair[1 - version]])
        for reverse in (0, 1):
            index = row["probes"][2 * version + reverse]
            assert type(index) is int and 0 <= index < len(logs)
            log = logs[index]
            assert log["sha"] == prompt(texts, q["cue"], pair[::-1] if reverse else pair)
            correct.append(prediction(log) == 32 + (version ^ reverse))
    assert (row["probes"][:2] == row["probes"][2:]) == (not hit)
    assert row["copy"] is all(copied) and row["hit"] is hit
    assert row["answer"] is all(correct) and row["strict"] is (hit and all(correct))
    assert hit or not (all(copied) or all(correct))


def costs(out, logs, vocab):
    timing = json.loads((out / "timing.json").read_text())
    for key, name in (("base", "library.db"), ("alternate", "complement.db")):
        info = timing[key]
        assert info["postings"] == sum(map(len, vocab.values()))
        assert info["bytes"] == (out / name).stat().st_size
        assert len(info["plans"]) == 3
        for plan in info["plans"]:
            assert "SEARCH" in plan and "SCAN" not in plan and "TEMP B-TREE" not in plan
    widths = sorted(log["width"] for log in logs)
    start, batches, padded = 0, 0, 0
    for j, w in enumerate(widths):
        assert w <= 6144
        if j - start == 48 or w * (1 + j - start) > 6144:
            batches += 1
            padded += (j - start) * widths[j - 1]
            start = j
    expected = dict(input=sum(widths), calls=len(widths), longest=widths[-1], batches=batches + 1,
                    padded=padded + (len(widths) - start) * widths[-1])
    assert expected.items() <= timing["reader"].items()


def corruptions(row, q, docs, logs):
    assert row["strict"] and row["arm"] == "source"
    p = row["probes"]
    trials = [dict(ids=q["foils"]), dict(ids=[row["at"] + 1]), dict(probes=p[::-1][:2] + p[2:]),
              dict(probes=p[1::-1] + p[2:]), dict(probes=p[:2] * 2),
              dict(answer=False), dict(copy=False), dict(strict=False), dict(hit=False)]
    first = logs[p[0]]
    tied = [first["logits"][0]] * 2
    damaged = [dict(sha=""), dict(answer="B"), dict(logits=tied), dict(ids=[33, 32])]
    for change, log in [(x, first) for x in trials] + [({}, dict(first, **x)) for x in damaged]:
        altered = logs.copy()
        altered[p[0]] = log
        try:
            verify_read(dict(row, **change), q, [q["stamp"]], docs, altered)
        except AssertionError:
            continue
        raise ValueError(f"Accepted corruption {change} {log}")
    return len(trials) + len(damaged)


def recount(q, r, next_route, rows, docs, logs, routing, groups):
    i, at, target = q["i"], r["at"], q["stamp"]
    trace = r["trace"]
    top = [hit["stamp"] for hit in trace["hits"]]
    exact = r["exhaustive"]
    routing[str(at)].update(n=1, shared=r["shared"], selected=r["selected"],
                            visited=target in trace["candidates"], top4=target in top,
                            top1=top[:1] == [target], all4=target in exact, all1=exact[:1] == [target],
                            reads=trace["reads"], candidates=len(trace["candidates"]), lookups=trace["lookups"])
    expected = dict(one=top[:1], four=top, source=[target], off=[], latest=[at],
                    group=sorted(q["foils"] + [target], reverse=True),
                    hint=[x["stamp"] for x in r["hint"]["hits"]][:1],
                    rotate=[x["stamp"] for x in next_route["trace"]["hits"]][:1])
    for arm, ids in expected.items():
        row = rows[at, i, arm]
        verify_read(row, q, ids, docs, logs)
        calls = [logs[j] for j in row["probes"]]
        tally = dict(n=1, hit=row["hit"], strict=row["strict"], answer=row["answer"], copy=row["copy"],
                     passages=len(ids), reader_error=row["hit"] - row["strict"], calls=len(calls),
                     input=sum(c["width"] for c in calls), ties=sum(c["logits"][0] == c["logits"][1] for c in calls),
                     correct_calls=sum(prediction(c) == t for c, t in zip(calls, (32, 33, 33, 32))))
        for suffix in ("", f'-band{q["band"]}', "-low" if r["low"] else "-other"):
            groups[f"{at}{suffix}-{arm}"].update(tally)


def audit(index, texts, out, pilot):
    docs = dict(enumerate(lines(out / "docs.jsonl"), 1))
    queries = lines(out / "queries.jsonl")
    panel(index, texts, pilot, docs, queries)
    vocab = {s: terms(d["body"]) for s, d in docs.items()}
    archive(out / "library.db", docs, vocab, False)
    archive(out / "complement.db", docs, vocab, True)
    logs = lines(out / "logits.jsonl")
    costs(out, logs, vocab)
    reads = lines(out / "reads.jsonl")
    rows = {(r["at"], r["i"], r["arm"]): r for r in reads}
    assert len(rows) == len(reads) == len(queries) * 3 * 8
    assert len({x["sha"] for x in logs}) == len(logs)
    assert {j for r in reads for j in r["probes"]} == set(range(len(logs)))
    groups, routing = defaultdict(Counter), defaultdict(Counter)
    saved = iter(lines(out / "routes.jsonl"))
    postings = defaultdict(list)
    last, n = 0, len(docs)
    for at in (n // 4, n // 2, n):
        for s in range(last + 1, at + 1):
            for word in vocab[s]:
                postings[word].append(s)
        last = at
        prefix = [route(q, at, postings, vocab, docs) for q in queries]
        for j, (q, r) in enumerate(zip(queries, prefix)):
            assert r == next(saved), (q["i"], at)
            recount(q, r, prefix[(j + 1) % len(queries)], rows, docs, logs, routing, groups)
        assert groups[f"{at}-group"]["copy"] == len(queries)
        assert groups[f"{at}-off"]["answer"] == groups[f"{at}-latest"]["answer"] == 0
    assert next(saved, None) is None
    gains = [[] for _ in range(3)]
    for q in queries:
        a, b = (rows[n, q["i"], arm]["strict"] for arm in ("one", "rotate"))
        gains[q["band"]].append(a - b)
    rng = random.Random(6082)
    draws = sorted(sum(b[int(rng.random() * len(b))] for b in gains for _ in b) for _ in range(5000))
    interval = [x / len(queries) for x in (sum(map(sum, gains)), draws[124], draws[4875])]
    assert json.loads((out / "scores.json").read_text()) == dict(groups=groups, routing=routing, delta=interval)
    source = next(q for q in queries if rows[n, q["i"], "source"]["strict"])
    rejected = corruptions(rows[n, source["i"], "source"], source, docs, logs)
    print(out.name, len(docs), "passages,", len(rows), "paired reads,", len(logs), "prompts.",
          rejected, "corruptions rejected.")
    if pilot:
        assert groups[f"{n}-source"]["strict"] >= 22
        assert min(groups[f"{n}-band{b}-source"]["strict"] for b in range(3)) >= 6
        print("Pilot source, foil, lookup and reader gates passed.")
    else:
        wins = groups[f"{n}-one"]["strict"]
        print("Strict wins", wins, "of 192, paired difference and interval", interval,
              "usable", wins >= 96 and interval[1] > 0)


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run with assertions enabled")
    src, corpus, root = map(Path, sys.argv[1:])
    data = sources(src, corpus)
    audit(*data, root / "pilot", True)
    audit(*data, root / "run", False)
