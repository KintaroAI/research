"""F635 CPU verification of stored event codes and archived frozen-reader decisions."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from memory_fetch import FILES
from . import codes_audit as codec
from .bridge_audit import verify_top
from .campaign import verify
from .graph_audit import digest, load
from .prefix_audit import partitions
from .read_audit import TEXT, RECALL, audit, recount


METHODS = tuple(codec.WIDTH)
BASE = (*TEXT, *RECALL)


def check(ok, where):
    if not ok:
        raise ValueError(f"F635 audit mismatch at {where}")


def vocabulary(prior, qwen):
    path = qwen/"tokenizer.json"
    check(digest(path) == FILES[path.name], "Qwen tokenizer")
    tokenizer = Tokenizer.from_file(str(path))
    for split in ("train", "test"):
        events = load(prior/f"{split}_events.json")
        ids = np.load(prior/f"{split}_ids.npy", allow_pickle=False)
        expected = [tokenizer.encode(s+"\n", add_special_tokens=False).ids for s in events]
        check(ids.dtype == np.int64 and np.array_equal(ids, expected), (split, "event tokens"))
        if split == "train":
            words = [set(col) for col in ids.T]
        else:
            check(ids.shape == (384, 8) and all(set(col) <= w for col,w in zip(ids.T, words)),
                  "test words outside training positions")
    return tokenizer


def reference(prior, out, panels, events):
    owner = load(prior/"test.json")["owner"]
    saved = load(out/"reference.json")
    check(saved == {k:v for k,v in owner.items() if k != "timing"}, "F627 replay")
    verified = audit(saved, "owner", False, panels, events)
    check(verified["passed"] and [(verified["scores"][k]["rows"], verified["scores"][k]["panels"])
          for k in ("Text", "Empty", "Soft", "Reverse", "Fixed", "Unrelated")] ==
          [(1015,119), (0,0), (1014,118), (10,0), (512,0), (0,0)], "F627 controls")
    rows = saved["rows"]
    for i, row in enumerate(rows):
        other = rows[i ^ 4]
        check(sorted(row["event"][:-1].split()) == sorted(other["event"][:-1].split())
              and row["gold"] != other["gold"] and row["suffix"] == other["suffix"],
              (i, "actor reversal"))
    return rows


def verify_rows(rows, prior, tokenizer):
    """Check the winning strings and both scores on duplicate and permuted requests."""
    check(len(rows) == len(prior) == 1024, "question coverage")
    fields = ("address", "pred", "top")
    families = dict(Text="Text", ReverseText="Text", Empty="Empty", Nearest="Nearest")
    families.update({k:"Soft" for k in ("Soft", "Reverse", "Fixed", "Unrelated", "Constant")})
    seen, words = {}, {}
    for i, (row, original) in enumerate(zip(rows, prior, strict=True)):
        check(all(row[k] == v for k,v in original.items() if k not in fields), (i, "question"))
        for field in fields:
            check(row[field].keys() == set(BASE+METHODS) and
                  all(row[field][k] == original[field][k] for k in BASE), (i, field, "reference"))
        for k in BASE+METHODS:
            j = verify_top(row["top"][k], row["pred"][k], (i, k))
            if row["pred"][k] is not None:
                if j not in words:
                    words[j] = tokenizer.decode([j], skip_special_tokens=False)
                check(words[j] == row["pred"][k], (i, k, "token string"))
            addr = row["address"][k]
            if k in METHODS:
                check(type(addr) is int and addr == original["address"]["Text"], (i, k, "pointer"))
            # The raw vector must also reproduce every soft wrong-address reference.
            key = families.get(k, "Soft" if k == "Raw" else k), addr, row["suffix"]
            output = row["pred"][k], row["top"][k]
            check(seen.setdefault(key, output) == output, (i, k, "identical request"))
    check(sum(k[0] == "Soft" for k in seen) == 768, "distinct raw requests")


def structure(rows):
    pairs, panels = [], []
    for i in range(0, len(rows), 8):
        panel = []
        for j in (i, i+2):
            pair = tuple(sorted((rows[j]["address"]["Text"], rows[j ^ 4]["address"]["Text"])))
            panel.append(pair)
        panels.append(frozenset(panel))
        pairs.extend(panel)
    unique = set(pairs)
    check(len(unique) == 192 and {i for pair in unique for i in pair} == set(range(384))
          and len(set(panels)) == 96, "actor-pair and panel coverage")
    return unique, panels


def collisions(name, data, vectors, structure, rows):
    codes = [tuple(a[i].tobytes() for a in data.values()) for i in range(len(vectors))]
    pairs, panels = structure
    bad = {(a,b) for a,b in pairs if codes[a] == codes[b]}
    possible = {i for i,p in enumerate(panels) if p.isdisjoint(bad)}
    answers = {}
    for i, row in enumerate(rows):
        j = row["address"]["Text"]
        key = vectors[j].tobytes(), row["suffix"]
        value = row["pred"][name], row["top"][name]
        check(answers.setdefault(key, value) == value, (name, i, "identical decoded inputs"))
    item = dict(distinct_codes=len(set(codes)), reversal_pairs=len(pairs), collisions=len(bad),
                panel_ceiling=len(possible), distinct_ceiling=len({panels[i] for i in possible}))
    return item, possible


def bootstrap(panels):
    labels = sorted(set(panels))
    check(len(labels) == 24, "name-pair clusters")
    group = [labels.index(p) for p in panels]
    draws = np.random.default_rng(635).multinomial(24, [1/24]*24, size=20000)
    weights = draws[:, group]
    def interval(values, indices):
        den = weights[:, sorted(indices)].sum(1)
        check(den.min() > 0, "empty sample")
        samples = (weights @ values)/den
        return dict(point=float(values.sum()/len(indices)),
                    ci95=np.percentile(samples, [2.5, 97.5]).tolist(), clusters=24)
    return interval


def score(rows, name, keys, interval, baseline, possible, saved):
    counts, solved = recount(rows, name, 8)
    check(solved <= possible, (name, "solved an indistinguishable reversal"))
    pairs = sum(all(row["pred"][name] == row["gold"] for row in rows[i:i+2])
                for i in range(0, len(rows), 2))
    retained = solved & baseline
    unique = {keys[i] for i in solved}
    before = {keys[i] for i in baseline}
    counts.update(role_pairs=pairs, retained=len(retained), lost=len(baseline-solved),
                  gained=len(solved-baseline), passed=len(retained) >= 107,
                  distinct_retained=len(unique & before), distinct_lost=len(before-unique),
                  distinct_gained=len(unique-before))
    for field, value in counts.items():
        if field not in {"against_reversed", "order"}:
            check(saved[field] == value, (name, field, value))
    all_panels = set(range(len(keys)))
    def flags(s):
        return np.array([int(i in s) for i in range(len(keys))])
    counts["retention"] = interval(flags(retained), baseline)
    counts["delta"] = interval(flags(solved)-flags(baseline), all_panels)
    for field in ("retention", "delta"):
        truth, target = counts[field], saved[field]
        check(target["clusters"] == 24 and truth["point"] == target["point"] and
              np.allclose(truth["ci95"], target["ci95"], rtol=0, atol=1.e-12), (name, field))
    return counts


def diagnostic(name, report, vectors, ids):
    # A deterministic nearest-token diagnostic can only choose one token per
    # identical input and slot, and at most one full event per distinct input.
    _, index = np.unique(vectors, axis=0, return_inverse=True)
    groups = [np.flatnonzero(index == i) for i in np.unique(index)]
    limits = [sum(int(np.unique(ids[g, j], return_counts=True)[1].max()) for g in groups)
              for j in (0, 1, 3, 5, 6)]
    correct = report["correct"]
    cosine = report["mean_cosine"]
    check(report["n"] == len(ids) == 384 and len(correct) == len(cosine) == 5 and
          all(type(k) is int and 0 <= k <= limit for k,limit in zip(correct, limits)) and
          all(abs(c) <= 1.00001 for c in cosine) and
          max(0, sum(correct)-4*len(ids)) <= report["exact"] <= min(len(groups), min(correct)),
          (name, "token diagnostic bounds"))
    return dict(correct_ceiling=limits, exact_ceiling=len(groups))


def run(prior, books, qwen, out, spec):
    verify(out, spec)
    splits, panels, events = partitions(prior)
    original = reference(prior, out, panels, events)
    prior_hashes = load(prior/"qualification.json")["files"]
    for f in ("test.npy", "test_ids.npy", "train_ids.npy", "table.npy"):
        check(digest(prior/f) == prior_hashes[f], (f, "F627 archive"))
    check(digest(prior/"test.json") == load(prior/"replay.json")["sha256"] and
          digest(prior/"adapter.pt") == load(prior/"fit.json")["sha256"], "F627 replay or checkpoint")
    replay = load(out/"replay.json")
    check(replay["summary"] == digest(out/"summary.json") and replay["decisions"] == 9216,
          "frozen reader replay")
    reported = load(out/"summary.json")
    rows = reported["rows"]
    verify_rows(rows, original, vocabulary(prior, qwen))
    pairs = structure(rows)
    interval = bootstrap(panels)
    _, base = recount(rows, "Soft", 8)
    check(len(base) == 118 and len({pairs[1][i] for i in base}) == 89, "F627 eligible panels")
    report = dict(splits=splits, raw_panels=len(base), draws=20000, seed=635,
                  diagnostic_check="Bounds only. Frozen reader and diagnostic logits are not rerun.")
    for field in ("metrics", "collision", "storage", "reconstruction"):
        check(reported[field].keys() == set(METHODS), (field, "codec coverage"))
        report[field] = {}
    proof = load(books/"audit.json")
    for f in ("books.npz", "summary.json", "fit.json"):
        check(digest(books/f) == proof["files"][f], (f, "F634 audit"))
    x = np.load(prior/"test.npy", allow_pickle=False)
    ids = np.load(prior/"test_ids.npy", allow_pickle=False)
    codec.units(x, (384, 768), "F627 event vectors")
    check(len(np.unique(x, axis=0)) == len(x), "duplicate F627 event vectors")
    dictionaries = codec.dictionaries(books)
    with ThreadPoolExecutor(max_workers=4) as pool:
        expected = codec.assignments(x, dictionaries, pool)
    for name in METHODS:
        path = out/(name+".npz")
        data = codec.archive(path)
        size = codec.payload(name, data, x, expected)
        y, dictionary = codec.decode(data, dictionaries)
        codec.units(y, x.shape, (name, "decoded event vectors"))
        store = dict(payload=size, dictionary=dictionary, width=size//len(x),
                     decoded_sha256=sha256(y.tobytes()).hexdigest())
        check(all(reported["storage"][name][k] == v for k,v in store.items()), (name, "storage"))
        report["storage"][name] = dict(**store, file_sha256=digest(path))
        ceiling, possible = collisions(name, data, y, pairs, rows)
        check(all(reported["collision"][name][k] == v for k,v in ceiling.items()), (name, "collisions"))
        report["collision"][name] = ceiling
        item = score(rows, name, pairs[1], interval, base, possible, reported["metrics"][name])
        item["passage_kept"] = proof["methods"][name]["kept"]
        report["metrics"][name] = item
        report["reconstruction"][name] = diagnostic(name, reported["reconstruction"][name], y, ids)
    check(reported["reconstruction"]["Raw"] == load(prior/"replay.json")["reconstruction"],
          "F627 raw reconstruction")
    report["sha256"] = dict(reference=digest(out/"reference.json"), summary=digest(out/"summary.json"),
                            books_audit=digest(books/"audit.json"), spec=digest(spec))
    (out/"audit.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print("F635 checked all payloads and answer counts", {k:r["retained"] for k,r in report["metrics"].items()})


if __name__ == "__main__":
    if len(sys.argv) != 6:
        sys.exit("usage: python -B -m e5_memory.rolecodes_audit PRIOR BOOKS QWEN OUT SPEC")
    run(*map(Path, sys.argv[1:]))
