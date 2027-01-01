"""F612. Build a reproducible cache of pure E5 calls, with full span accounting."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from time import perf_counter

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, __version__ as hf_version
from .flat import key, dot
from .inputs import cases
from .model import check, digest, REV


WIDTH, OVERLAP = 480, 32
Q, P = "query: ", "passage: "


def windows(ids):
    start = 0
    while True:
        part = ids[start:start+WIDTH]
        yield part
        if start + len(part) >= len(ids):
            break
        start += WIDTH-OVERLAP


class Encoder:
    def __init__(self, path):
        check(path)
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.tok.model_max_length = 1 << 30  # explicit windowing below
        self.pre = {prefix:self.tok.encode(prefix, add_special_tokens=False) for prefix in (P,Q)}
        self.net, info = AutoModel.from_pretrained(path, local_files_only=True,
            use_safetensors=True, output_loading_info=True, attn_implementation="sdpa")
        if (info["missing_keys"] or info["mismatched_keys"] or
                set(info["unexpected_keys"]) - {"embeddings.position_ids"}):
            raise ValueError(f"checkpoint mismatch {info}")
        if not torch.equal(self.net.embeddings.position_ids, torch.arange(512)[None, :]):
            raise ValueError("invalid positional encoding")
        self.net.eval().requires_grad_(False).cuda()

    def split(self, text, prefix):
        ids = self.tok.encode(text, add_special_tokens=False)
        if prefix == Q and len(ids) > WIDTH:
            raise ValueError("question needs a different encoder budget")
        prefix_ids = [self.tok.cls_token_id] + self.pre[prefix]
        parts = [prefix_ids + part + [self.tok.sep_token_id] for part in windows(ids)]
        if max(map(len, parts)) > 512:
            raise ValueError("window too long")
        rebuilt = parts[0][len(prefix_ids):-1].copy()
        for part in parts[1:]:
            payload = part[len(prefix_ids):-1]
            if payload[:OVERLAP] != rebuilt[-OVERLAP:]:
                raise ValueError("gap between windows")
            rebuilt.extend(payload[OVERLAP:])
        if rebuilt != ids:
            raise ValueError("incomplete content coverage")
        return len(ids), parts

    @torch.inference_mode()
    def batch(self, parts):
        x = np.full((len(parts), max(map(len,parts))), self.tok.pad_token_id, np.int64)
        lengths = np.array(list(map(len,parts)))
        for row, part in zip(x, parts):
            row[:len(part)] = part
        mask = torch.from_numpy(np.arange(x.shape[1]) < lengths[:, None]).cuda()
        hidden = self.net(input_ids=torch.from_numpy(x).cuda(), attention_mask=mask.long()).last_hidden_state
        means = hidden.float().masked_fill(~mask[..., None], 0.).sum(1) / mask.sum(1, keepdim=True)
        return F.normalize(means, dim=1).cpu().numpy()


def qualify(enc, root):
    first = {}
    for _, name, case in cases(root):
        if name not in first:
            first[name] = case
        if len(first) == 10:
            break
    if len(first) != 10:
        raise ValueError("missing input family")
    examples = [("Which animal barks?",Q), ("A dog barks.",P), ("A kettle boils water.",P)]
    for case in first.values():
        examples.extend([(case.records[0],P), (case.queries[0].text,Q)])
    parts = []
    for text, prefix in examples:
        _, rows = enc.split(text, prefix)
        if len(rows) == 1 and rows[0] != enc.tok.encode(prefix+text):
            raise ValueError("prefix tokenization mismatch")
        parts.append(rows[0])
    reference = np.concatenate([enc.batch([p]) for p in parts])
    enc.net.half()
    measured = enc.batch(parts)
    cosine = np.einsum("ij,ij->i", reference, measured)
    if not np.isfinite(cosine).all() or min(cosine) < .999:
        raise ValueError(f"precision error {min(cosine)}")
    if dot(measured[1:3],measured[0]).argmax() != 0:
        raise ValueError("literal control failed")
    # The distinctive answer occurs beyond token 512 and is absent from the first window.
    # Choose filler to occupy the entire first window.
    pad = "kettle " * 540
    n, rows = enc.split(pad + "A dog barks. " * 60, P)
    scores = dot(enc.batch(rows), measured[0])
    if n <= 512 or scores[-1] <= scores[0]:
        raise ValueError("late literal control failed")
    return dict(precision_pairs=len(cosine), min_cosine=float(min(cosine)),
                late_tokens=n, late_scores=scores.tolist(), examples=list(first))


def collect(root):
    texts = {}
    counts = Counter()
    for panel, name, case in cases(root):
        for prefix, values in ((P,case.records),(Q,[q.text for q in case.queries])):
            for val in values:
                counts[prefix] += 1
                texts.setdefault(key(prefix+val), (val,prefix))
    return texts, counts


def run(args):
    args.out.mkdir(parents=True,exist_ok=True)
    args.cache.mkdir(parents=True,exist_ok=False)
    enc = Encoder(args.model)
    pilot = qualify(enc, args.sources)
    print("Admission", pilot, flush=True)
    (args.out/"admission.json").write_text(json.dumps(pilot, indent=2))
    start = perf_counter()
    texts, counts = collect(args.sources)
    print("Unique inputs", len(texts), counts, flush=True)
    collected = perf_counter()
    index, parts = {}, []
    tokens, splits = Counter(), Counter()
    for h, (text, prefix) in texts.items():
        count, rows = enc.split(text, prefix)
        tokens[prefix] += count
        splits[len(rows)] += 1
        index[h] = [len(parts), len(parts)+len(rows)]
        parts.extend(np.asarray(row, dtype=np.int32) for row in rows)
    del texts
    tokenized = perf_counter()
    print("Tokenized", len(parts), tokens, splits, flush=True)
    vectors = np.lib.format.open_memmap(args.cache/"vectors.npy", dtype="float32",
                                        mode="w+", shape=(len(parts), 768))
    order = sorted(range(len(parts)), key=lambda i:len(parts[i]), reverse=True)
    i, padded, batches = 0, 0, 0
    torch.cuda.reset_peak_memory_stats()
    while i < len(order):
        n = min(256, 16384 // len(parts[order[i]]))
        ids = order[i:i+n]
        v = enc.batch([parts[x] for x in ids])
        if not np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5):
            raise ValueError("invalid embedding")
        vectors[ids] = v
        batches += 1
        padded += len(ids)*len(parts[ids[0]])
        i += len(ids)
        if batches % 300 == 0 or i==len(parts):
            print(f"Vectors {i}/{len(parts)}, {padded} padded tokens, {perf_counter()-tokenized:.1f}s", flush=True)
    vectors.flush()
    end = perf_counter()
    (args.cache/"index.json").write_text(json.dumps(index, separators=(",", ":")))
    meta = dict(revision=REV, width=WIDTH, overlap=OVERLAP, occurrences=counts,
                split_histogram=splits, unique_content_tokens=tokens, vectors=len(parts),
                actual_tokens=sum(map(len,parts)), padded_tokens=padded, batches=batches,
                gather_s=collected-start, tokenize_s=tokenized-collected, encode_s=end-tokenized,
                torch=torch.__version__, transformers=hf_version, numpy=np.__version__,
                device=torch.cuda.get_device_name(), peak_allocated=torch.cuda.max_memory_allocated(),
                files={f:digest(args.cache/f) for f in ("index.json","vectors.npy")})
    for dest in (args.cache, args.out):
        (dest/"meta.json").write_text(json.dumps(meta, indent=2))
    print(meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("sources","model","cache","out"):
        p.add_argument("--"+name, required=True, type=Path)
    run(p.parse_args())
