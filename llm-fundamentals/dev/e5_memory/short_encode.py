"""F615. Save shorter E5 windows and their exact original WordPiece IDs."""
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from .encode import Encoder, P, Q, collect, hf_version
from .audit import load, require, save
from .flat import Vectors, dot
from .model import digest, REV

WIDTH, OVERLAP = 120, 8


def parts(ids):
    start = 0
    while True:
        part = ids[start:start+WIDTH]
        yield part
        if start + len(part) >= len(ids):
            break
        start += WIDTH - OVERLAP


def split(ids):
    chunks = list(parts(ids))
    rebuilt = chunks[0].copy()
    for piece in chunks[1:]:
        require(piece[:OVERLAP] == rebuilt[-OVERLAP:], "boundary mismatch")
        rebuilt.extend(piece[OVERLAP:])
    require(rebuilt == ids, "lost or duplicated WordPiece")
    return chunks


def passage_ids(enc, ids):
    row = [enc.tok.cls_token_id] + enc.pre[P] + list(ids) + [enc.tok.sep_token_id]
    require(len(row) <= 512, "overlong input")
    return row


def encode(enc, vectors, rows):
    start = perf_counter()
    order = sorted(rows, key=lambda i:len(rows[i]), reverse=True)
    batches = padded = cursor = 0
    torch.cuda.reset_peak_memory_stats()
    while cursor < len(order):
        length = len(rows[order[cursor]])
        ids = order[cursor:cursor+min(256, 24576//length)]
        batch = enc.batch([rows[i] for i in ids])
        require(np.allclose(np.linalg.norm(batch, axis=1), 1., atol=1e-5), "invalid embedding")
        vectors[ids] = batch
        cursor += len(ids)
        padded += len(ids)*length
        batches += 1
        if batches % 200 == 0 or cursor == len(order):
            print(f"Encoded {cursor}/{len(order)} windows, {padded} padded tokens, "
                  f"{perf_counter()-start:.1f}s", flush=True)
    vectors.flush()
    return dict(batches=batches, encoded=len(rows), padded_tokens=padded,
                actual_tokens=sum(map(len, rows.values())), encode_s=perf_counter()-start,
                peak_allocated=torch.cuda.max_memory_allocated())


def pilot(enc):
    q = enc.split("Which animal barks?", Q)[1][0]
    ids = enc.tok.encode("kettle " * 144 + "A dog barks. " * 30, add_special_tokens=False)
    rows = [q] + [passage_ids(enc, x) for x in split(ids)]
    fp32 = np.concatenate([enc.batch([row]) for row in rows])
    enc.net.half()
    half = enc.batch(rows)
    cosine = np.einsum("ij,ij->i", fp32, half)
    scores = dot(half[1:], half[0])
    require(np.min(cosine) >= .999 and scores[-1] > scores[0], "precision or late cue")
    return dict(min_cosine=float(np.min(cosine)), late_scores=scores.tolist())


def run(sources, model, old, ref, folder, out):
    out.mkdir(parents=True, exist_ok=True)
    folder.mkdir(parents=True, exist_ok=False)
    before = load(ref/"meta.json")
    require(load(old/"meta.json") == before and (before["width"],before["overlap"]) == (480,32),
            "wrong reference")
    bank = Vectors(old)
    enc = Encoder(model)
    test = pilot(enc)
    print("Pilot", test, flush=True)
    start = perf_counter()
    texts, counts = collect(sources)
    require(texts.keys() == bank.index.keys(), "F612 input mismatch")
    index, pending, tokens, copy = {}, {}, [], {}
    totals = Counter()
    keys = list(texts)
    for offset in range(0, len(keys), 256):
        chunk = keys[offset:offset+256]
        encoded = enc.tok.backend_tokenizer.encode_batch(
            [texts[h][0] for h in chunk], add_special_tokens=False)
        for h, item in zip(chunk, encoded, strict=True):
            text, prefix = texts[h]
            ids = item.ids
            totals[prefix] += len(ids)
            a, b = bank.index[h]
            begin = len(tokens)
            if prefix == Q:
                require(b == a+1, "query split")
                tokens.append([])
                copy[begin] = a
            else:
                require(b-a == max(1, (len(ids)-32+447)//448), "wrong old window count")
                for piece in split(ids):
                    i = len(tokens)
                    tokens.append(piece)
                    if len(ids) <= WIDTH:
                        copy[i] = a
                    else:
                        pending[i] = np.asarray(passage_ids(enc, piece), dtype=np.uint16)
                if len(index) % 1024 == 0:
                    require(enc.tok.encode(text, add_special_tokens=False) == ids, "batch mismatch")
            index[h] = [begin, len(tokens)]
        if offset % 10240 == 0:
            print("Tokenized", offset+len(chunk), "inputs", len(tokens), "windows", flush=True)
    require(totals == before["unique_content_tokens"], "content count changed")
    n = len(tokens)
    require(len(copy)+len(pending) == n, "cache partition")
    raw = np.lib.format.open_memmap(folder/"tokens.npy", dtype="uint16", mode="w+",
                                    shape=(n, WIDTH+1))
    for i, row in enumerate(tokens):
        raw[i, 0] = len(row)
        raw[i, 1:1+len(row)] = row
    raw.flush()
    del tokens, texts, raw
    vec = np.lib.format.open_memmap(folder/"vectors.npy", dtype="float32", mode="w+", shape=(n, 768))
    vec[list(copy)] = bank.vectors[list(copy.values())]
    (folder/"index.json").write_text(json.dumps(index, separators=(",", ":")))
    pre = perf_counter()-start
    print("Ready", n, "copied", len(copy), "preparation seconds", pre, flush=True)
    stats = encode(enc, vec, pending)
    meta = dict(revision=REV, width=WIDTH, overlap=OVERLAP, occurrences=counts, copied=len(copy),
                vectors=n, unique_content_tokens=totals, prep_s=pre, pilot=test,
                device=torch.cuda.get_device_name(), numpy=np.__version__, torch=torch.__version__,
                transformers=hf_version, reference=before["files"],
                files={f:digest(folder/f) for f in ("index.json","tokens.npy","vectors.npy")}, **stats)
    for path in (out, folder):
        save(path/"meta.json", meta)
    print(meta)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
