"""F619. Answer-aligned E5 windows from SQuAD train, split by article.

The open evaluation inputs supply only an exclusion list of WordPiece hashes.
Question labels never enter the encoder. Keep the row provenance outside the
training matrices so the alignment and the exclusions can be audited later.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .audit import load, require, save
from .encode import Encoder, Q, hf_version
from .flat import key
from .inputs import cases
from .model import REV, digest
from .short_encode import WIDTH, OVERLAP, encode, passage_ids, pilot, split


SQUAD = "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955"
SHORT = {"index.json": "80c3c7d730b1f2da81c4213c40e50e61e8d68b8b4b0dda8b4b48e49959966a00",
         "tokens.npy": "b6c3607c9c196e9dfec268dcb27117aacc23ebed2c3aab6693049e37a157c1fc"}
SEED = 619
SPLITS = ("train", "dev", "test")


def content(ids):
    """Hash the unprefixed E5 input, including the actual length via byte count."""
    return sha256(np.asarray(ids, dtype="<u2").tobytes()).hexdigest()


def exclusions(enc, short, sources):
    meta = load(short/"meta.json")
    require((meta["revision"], meta["width"], meta["overlap"]) == (REV, WIDTH, OVERLAP)
            and (WIDTH, OVERLAP) == (120, 8), "changed F615 format")
    for name, expected in SHORT.items():
        require(meta["files"][name] == digest(short/name) == expected, name)
    rows = np.load(short/"tokens.npy", mmap_mode="r")
    banned = {content(r[1:1+int(r[0])]) for r in rows if r[0]}

    # F615 only stored the passage tokens. Rebuild every query from the open
    # input used by F615, checking coverage against its pinned index.
    index = load(short/"index.json")
    queries = {q.text for _, _, case in cases(sources) for q in case.queries}
    expected = {h for h, (a, b) in index.items() if b == a+1 and rows[a, 0] == 0}
    require({key(Q+q) for q in queries} == expected, "F615 query coverage")
    items = enc.tok.backend_tokenizer.encode_batch(sorted(queries), add_special_tokens=False)
    banned.update(content(item.ids) for item in items)
    return banned, len(queries)


def choose(offsets, windows, answer, context):
    """Maximize the smaller left/right token margin, breaking ties leftward."""
    start = answer["answer_start"]
    stop = start + len(answer["text"])
    require(0 <= start < stop <= len(context) and context[start:stop] == answer["text"],
            "answer does not match source characters")
    hits = [j for j, (lo, hi) in enumerate(offsets) if lo < stop and hi > start]
    if not hits:
        return None
    first, last = hits[0], hits[-1]
    best, margin = None, -1
    for i, part in enumerate(windows):
        lo = i*(WIDTH-OVERLAP)
        hi = lo + len(part)
        score = min(first-lo, hi-1-last)
        if score > margin and offsets[lo][0] <= start and stop <= offsets[hi-1][1]:
            best, margin = (lo, part), score
    return best


def select(enc, data, articles, banned, path):
    """Keep one occurrence per query. Share a passage row among its questions."""
    passages, queries, pos, owners = [], [], [], []
    leaves, cues = {}, set()
    counts = Counter()
    tokenizer = enc.tok.backend_tokenizer
    with path.open("x") as log:
        for article in articles:
            paragraphs = data[article]["paragraphs"]
            contexts = tokenizer.encode_batch([p["context"] for p in paragraphs],
                                              add_special_tokens=False)
            questions = tokenizer.encode_batch(
                [q["question"] for p in paragraphs for q in p["qas"]], add_special_tokens=False)
            cursor = 0
            for j, (p, context) in enumerate(zip(paragraphs, contexts, strict=True)):
                windows = split(context.ids)
                offsets = context.offsets
                for qa in p["qas"]:
                    question = questions[cursor].ids
                    cursor += 1
                    counts["seen"] += 1
                    found = choose(offsets, windows, qa["answers"][0], p["context"])
                    if found is None:
                        counts["no_containing_window"] += 1
                        continue
                    lo, window = found
                    xh, qh = content(window), content(question)
                    if xh in banned or qh in banned:
                        counts["excluded_content"] += 1
                        continue
                    if qh in cues or qh in leaves or xh in cues or xh == qh:
                        counts["duplicate_question_or_collision"] += 1
                        continue
                    if xh not in leaves:
                        leaves[xh] = len(passages)
                        owners.append(article)
                        passages.append(passage_ids(enc, window))
                    if owners[leaves[xh]] != article:
                        counts["duplicate_window_other_article"] += 1
                        continue
                    require(0 < len(question) <= 480, "question exceeds E5 policy")
                    cues.add(qh)
                    pos.append(leaves[xh])
                    queries.append([enc.tok.cls_token_id] + enc.pre[Q] + question
                                   + [enc.tok.sep_token_id])
                    row = dict(id=qa["id"], article=article, paragraph=j, start=lo,
                               pos=pos[-1], x_sha256=xh, q_sha256=qh)
                    print(json.dumps(row, separators=(",", ":")), file=log)
            require(cursor == len(questions), "unmatched question")
    hashes = cues.union(leaves)
    require(len(hashes) == len(queries)+len(passages) and hashes.isdisjoint(banned),
            "overlapping input content")
    require(len(passages) >= 1024 and set(owners) == set(articles), "missing article or too few leaves")
    skipped = sum(n for reason, n in counts.items() if reason != "seen")
    require(counts["seen"] == len(queries)+skipped, "question accounting")
    counts.update(windows=len(passages), questions=len(queries))
    return passages, queries, np.array(pos, dtype=np.int64), np.array(owners, dtype=np.int64), hashes, counts


def control(x, q, pos):
    """One question per distinct answer row, then rotate targets by one."""
    n = 256
    eligible, first = np.unique(pos, return_index=True)
    require(np.array_equal(eligible, np.arange(len(x))), "unreferenced passage")
    chosen = np.random.default_rng(SEED).choice(len(x), n, replace=False)
    scores = np.einsum("ik,jk->ij", q[first[chosen]], x[chosen], dtype=np.float64)
    top = scores.argmax(axis=1)
    hits = int((top == np.arange(n)).sum())
    rotated = int((np.roll(top, 1) == np.arange(n)).sum())
    result = dict(hits=hits, rotated=rotated, n=n)
    require(hits >= .05*n and hits > rotated, ("answer alignment", result))
    return result


def run(squad, model, short, out, sources):
    start = perf_counter()
    require(digest(squad) == SQUAD, "wrong SQuAD training file")
    data = load(squad)["data"]
    require(len(data) == len({item["title"] for item in data}) == 442, "article coverage")
    order = np.random.default_rng(SEED).permutation(len(data)).tolist()
    out.mkdir(parents=True, exist_ok=False)
    enc = Encoder(model)
    require(not enc.net.training and not any(p.requires_grad for p in enc.net.parameters()),
            "unfrozen E5")
    test = pilot(enc)  # same precision check and conversion to FP16 as F615
    banned, n_queries = exclusions(enc, short, sources)
    info = dict(revision=REV, squad=SQUAD, short=SHORT, seed=SEED, width=WIDTH, overlap=OVERLAP,
                open_contents=len(banned), open_questions=n_queries, pilot=test,
                device=torch.cuda.get_device_name(), transformers=hf_version, torch=torch.__version__,
                numpy=np.__version__, files={}, provenance={}, controls={}, counts={}, articles={})
    print("F615 exclusions", len(banned), n_queries, test, flush=True)
    for name, articles in zip(SPLITS, (order[:354], order[354:398], order[398:]), strict=True):
        sidecar = out/f"{name}.jsonl"
        passages, queries, pos, owners, hashes, counts = select(enc, data, articles, banned, sidecar)
        print(name, counts, flush=True)
        banned.update(hashes)
        rows = dict(enumerate(passages+queries))
        scratch = out/f"{name}.tmp.npy"
        matrix = np.lib.format.open_memmap(scratch, mode="w+", dtype="f4", shape=(len(rows), 768))
        counts.update(encode(enc, matrix, rows))
        x, q = matrix[:len(passages)], matrix[len(passages):]
        info["controls"][name] = control(x, q, pos)
        print(name, "alignment", info["controls"][name], flush=True)
        archive = out/f"{name}.npz"
        np.savez(archive, x=x, q=q, pos=pos, article=owners)
        del x, q, matrix
        scratch.unlink()
        info["articles"][name] = articles
        info["counts"][name] = dict(counts)
        info["files"][archive.name] = digest(archive)
        info["provenance"][sidecar.name] = digest(sidecar)
    require(sum(c["seen"] for c in info["counts"].values()) == 87599, "SQuAD coverage")
    info["seconds"] = perf_counter()-start
    save(out/"manifest.json", info)
    print("Prepared all splits in", info["seconds"], "seconds", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("squad", "model", "short", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--sources", type=Path, default=Path.home()/"data/research/memory-eval/sources")
    run(**vars(parser.parse_args()))
