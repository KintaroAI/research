"""F624. Construct one frozen window stream and a separate evaluation panel.

All stream positions, cache rows and question rows are zero based. Public record
numbers are one based as in memory_eval. Only stream.npy goes to the index.
"""
from collections import Counter
from hashlib import sha256
import json

import numpy as np

from memory_eval import longmemeval, musique, public
from .audit import load, log, require, save
from .flat import key
from .model import REV, digest


SEED = 624
SHORT_META = "c5e1477bedba2bc994413e789153dcc7a9e272f8696210fff81c25e5d580b41c"
ARTICLES = "df9478b01097f0df9d178f2a52b753dd4d5f679e30461aeb8258c5b8b4d13f16"
EXPECTED = dict(unique=131072, old=638, articles=43, newer=168, two=64, three=32, four=32)


def verify_sources(short, work, sources):
    """Pin both metadata files before trusting their lists of file digests."""
    public.verify_files(sources)
    require(digest(short/"meta.json") == SHORT_META, "F615 metadata")
    require(digest(work/"manifest.json") == ARTICLES, "F619 manifest")
    meta, articles = load(short/"meta.json"), load(work/"manifest.json")
    for info in (meta, articles):
        require((info["revision"], info["width"], info["overlap"]) == (REV, 120, 8),
                "incompatible E5 caches")
    files = articles["files"] | articles["provenance"]
    for folder, hashes in ((short, meta["files"]), (work, files)):
        for name, expected in hashes.items():
            require(digest(folder/name) == expected, str(folder/name))
    return dict(short=len(meta["files"]), articles=len(files))


def article_windows(work):
    """Use distinct training/development distractors. Keep test rows for targets."""
    vectors, windows = {}, {}
    for split in ("train", "dev", "test"):
        rows = list(log(work/f"{split}.jsonl"))
        with np.load(work/f"{split}.npz") as data:
            vectors[split] = data["x"]
            positions, owners = data["pos"], data["article"]
            if split == "test":
                test_rows, questions = rows, data["q"]
        table = [None]*len(vectors[split])
        for r, pos in zip(rows, positions, strict=True):
            require(r["pos"] == pos and r["article"] == owners[pos], "F619 alignment")
            item = dict(source="squad", split=split, row=r["pos"], sha256=r["x_sha256"],
                        article=r["article"], paragraph=r["paragraph"], start=r["start"])
            if table[pos] is None:
                table[pos] = item
            require(table[pos]["sha256"] == r["x_sha256"], "conflicting window ID")
        require(None not in table, "F619 unreferenced window")
        windows[split] = table
    require((len(windows["test"]), len(questions)) == (2654, 8439), "F619 test split")
    return vectors, windows, test_rows, questions


def wordpieces(tokens, row):
    """Match F619 route_data.content, excluding length, padding and E5 prefixes."""
    n = int(tokens[row, 0])
    require(0 < n <= 120, "not a passage")
    return sha256(tokens[row, 1:1+n].astype("<u2", copy=False).tobytes()).hexdigest()


def public_pool(cases, source, index, tokens):
    # Use the first occurrence as provenance for repeated distractor content.
    windows, seen = {}, set()
    for case in cases:
        for number, text in enumerate(case.records, 1):
            start, end = index[key("passage: " + text)]
            if start in seen:
                continue
            seen.add(start)
            for row in range(start, end):
                h = wordpieces(tokens, row)
                windows.setdefault(h, dict(source=source, row=row, sha256=h, case=case.id,
                                           record=number, window=row-start))
    return windows


def multihop(cases, index, tokens):
    """Choose by case ID, then collapse shared support into a single address."""
    eligible = {2: {}, 3: {}, 4: {}}
    for case in cases:
        q, = case.queries
        spans = [index[key("passage: " + case.records[i-1])] for i in q.support]
        if all(b == a+1 for a, b in spans):
            eligible[len(spans)][case.id] = q, [a for a, _ in spans]
    require([len(v) for v in eligible.values()] == [502, 150, 73], "MuSiQue eligibility")
    rng = np.random.default_rng(SEED)
    targets, panel = {}, []
    for hops, group, count in ((2, "two", 64), (3, "three", 32), (4, "four", 32)):
        ids = sorted(eligible[hops])
        for j in rng.permutation(len(ids))[:count]:
            case = ids[j]
            q, rows = eligible[hops][case]
            support = []
            for number, row in zip(q.support, rows, strict=True):
                h = wordpieces(tokens, row)
                support.append(h)
                targets.setdefault(h, dict(source="musique", row=row, sha256=h, case=case,
                                           record=number, window=0))
            require(len(set(support)) == hops, "duplicate support within a query")
            a, b = index[key("query: " + q.text)]
            require(b == a+1 and tokens[a, 0] == 0, "MuSiQue cue")
            panel.append(dict(id=case, group=group, support=support, article=None, cue_row=a))
    require(len(targets) == 242, "distinct MuSiQue supports")
    return targets, panel


def interleave(rng, old, newer, articles, paragraphs, sessions):
    """Shuffle each 1,024-window block. Reserve 24 newer positions per doubling."""
    rng.shuffle(articles)
    rng.shuffle(paragraphs)
    rng.shuffle(sessions)
    first = old + sessions[:590]
    require(len(first) == 1024, "initial block")
    rng.shuffle(first)
    yield from first
    a, p, s = 0, 0, 590
    for step in range(7):
        n = 192*(1 << step)
        batch = newer[24*step:24*(step+1)] + articles[a:a+n-24]
        a += n-24
        rng.shuffle(batch)
        for j in range(0, n, 192):
            block = batch[j:j+192] + paragraphs[p:p+192] + sessions[s:s+640]
            p, s = p+192, s+640
            require(len(block) == 1024, "short distractor pool")
            rng.shuffle(block)
            yield from block


def prepare(short, work, sources, out):
    """Write the frozen stream, provenance, evaluated questions and aligned cues."""
    out.mkdir(parents=True, exist_ok=True)
    for name in ("stream.npy", "windows.jsonl", "panel.json", "cues.npy"):
        require(not (out/name).exists(), f"refusing to replace {out/name}")
    verify_sources(short, work, sources)
    index = load(short/"index.json")
    tokens = np.load(short/"tokens.npy", mmap_mode="r")
    bank = np.load(short/"vectors.npy", mmap_mode="r")
    vectors, windows, rows, questions = article_windows(work)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(2654).tolist()
    test = windows["test"]
    old = [test[i] for i in order[:192]]
    newer = [test[i] for i in order[192:360]]
    cases = list(musique.load(sources/"musique/musique_ans_v1.0_dev.jsonl"))
    targets, multi = multihop(cases, index, tokens)
    paragraphs = public_pool(cases, "musique", index, tokens)
    sessions = public_pool(longmemeval.load(sources/"longmemeval/longmemeval_s_cleaned.json"),
                           "longmemeval", index, tokens)
    require((len(paragraphs), len(sessions)) == (28997, 391823), "public content counts")
    for h in targets:
        del paragraphs[h]
    stream = interleave(rng, old + list(targets.values()), newer, windows["train"] + windows["dev"],
                        list(paragraphs.values()), list(sessions.values()))
    addresses = {}
    matrix = np.lib.format.open_memmap(out/"stream.npy", mode="w+", dtype="f4", shape=(131072, 768))
    with (out/"windows.jsonl").open("x") as f:
        for position, item in enumerate(stream):
            h = item["sha256"]
            require(h not in addresses, "duplicate content")
            addresses[h] = position
            source = vectors[item["split"]] if item["source"] == "squad" else bank
            matrix[position] = source[item["row"]]
            print(json.dumps(item, separators=(",", ":")), file=f)
    matrix.flush()
    require(len(addresses) == len(matrix), "stream length")

    def article_question(i, group):
        row = rows[i]
        return dict(id=row["id"], group=group, support=[row["x_sha256"]],
                    article=row["article"], cue_row=i)

    positions = set(order[:192])
    panel = [article_question(i, "old") for i, r in enumerate(rows) if r["pos"] in positions]
    require({r["support"][0] for r in panel} == {w["sha256"] for w in old}, "old target coverage")
    articles = {r["article"] for r in panel}
    panel.extend(multi)
    first = {}
    for i, r in enumerate(rows):
        first.setdefault(r["pos"], i)
    for j, pos in enumerate(order[192:360]):
        question = article_question(first[pos], "newer")
        start = 1024 << (j//24)
        require(start <= addresses[question["support"][0]] < 2*start, "newer target age")
        panel.append(question)

    cues = []
    for r in panel:
        r["support"] = [addresses[h] for h in r["support"]]
        require(r["group"] == "newer" or max(r["support"]) < 1024, "future support")
        source = bank if r["article"] is None else questions
        cues.append(source[r["cue_row"]])
    counts = dict(unique=len(addresses), articles=len(articles), **Counter(r["group"] for r in panel))
    require(counts == EXPECTED and len({r["id"] for r in panel}) == len(panel), counts)
    cues = np.stack(cues)
    for data in (matrix, cues):
        require(data.dtype == np.float32, "embedding precision")
        for i in range(0, len(data), 4096):
            require(np.max(np.abs(np.linalg.norm(data[i:i+4096], axis=1)-1)) <= 1e-5,
                    "non-unit embedding")
    np.save(out/"cues.npy", cues)
    save(out/"panel.json", panel)
    return counts
