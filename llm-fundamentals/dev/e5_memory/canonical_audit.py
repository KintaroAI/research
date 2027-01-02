"""F644. Verify a blocked preflight using the saved probes and only Qwen's input tensor."""
from decimal import Decimal, localcontext
from math import ldexp
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open
import torch

from memory_fetch import FILES
from .canonical_gate import sources, F638
from .audit import load, require, save
from .graph_audit import digest

V, CLASSES, WIDTH = 151643, 149773, 2048
ATOL = 1.e-12
SEED = 641
FAILED = {138110, 140750, 127158, 141942}


def partition(rows):
    """All representatives have distinct digests. Check duplicates byte for byte."""
    first = {}
    canonical = np.empty(len(rows), dtype=np.int64)
    for i, row in enumerate(rows):
        j = first.setdefault(sha256(row).digest(), i)
        if j != i:
            require(np.array_equal(row, rows[j]), "different rows in digest bucket")
        canonical[i] = j
    return canonical


def source_table(qwen):
    key, index = "model.embed_tokens.weight", "model.safetensors.index.json"
    require(digest(qwen/index) == FILES[index], "Qwen index")
    shard = load(qwen/index)["weight_map"][key]
    require(digest(qwen/shard) == FILES[shard], "Qwen input shard")
    with safe_open(str(qwen/shard), framework="pt", device="cpu") as f:
        table = f.get_slice(key)[:V].contiguous()
    require(table.dtype == torch.bfloat16 and table.shape == (V, WIDTH), "source rows")
    return table


def classes(table, aliases, out, proof):
    require({"aliases.json", "canonical.npy", "probe.json"} <= proof["files"].keys(),
            "qualification attachments")
    for name in ("aliases.json", "canonical.npy"):
        require(digest(aliases/name) == proof["files"][name] == digest(out/name), "F641 archive")
    previous = load(out/"aliases.json")
    raw = table.view(torch.uint8).numpy()
    canonical = np.load(out/"canonical.npy", allow_pickle=False)
    require(canonical.dtype == np.int64 and canonical.shape == (V,) and
            np.array_equal(canonical, partition(raw)), "minimum ID for every byte class")
    size = np.bincount(canonical, minlength=V)
    reps = np.flatnonzero(size)
    histogram = {str(k):n for k,n in Counter(size[reps].tolist()).items()}
    require(len(reps) == CLASSES and (size > 1).sum() == 56 and size[size > 1].sum() == 1926
            and size.max() == 600, "Qwen class sizes")
    require(previous["tokens"] == V and previous["unique"] == CLASSES and
            previous["affected"] == 1926 and previous["multiple"] == 56 and
            previous["class_histogram"] == histogram and
            previous["bytes_sha256"] == sha256(raw).hexdigest() and
            previous["canonical_sha256"] == proof["files"]["canonical.npy"] and
            previous["vocabulary"] == proof["vocabulary"], "F641 equivalence classes")
    info = proof["class_info"]
    expected = dict(ordinary=V, size=CLASSES, width=WIDTH, multiple=56, affected=1926, largest=600,
                    dtype="torch.float64", source_dtype="torch.bfloat16", atol=ATOL,
                    table_bytes=CLASSES*WIDTH*8, id_bytes=reps.nbytes, canonical_bytes=canonical.nbytes,
                    ids_sha256=sha256(reps).hexdigest(), canonical_sha256=sha256(canonical).hexdigest())
    for k in ("model_tokens", "tokenizer_tokens", "embedding_rows", "added_only", "unused_rows",
              "special_ids", "excluded_base_ids"):
        expected[k] = proof["vocabulary"][k]
    require(all(info[k] == v for k,v in expected.items()), "class table or eligibility")
    return canonical, previous["sample"]


def verify_pair(table, canonical, x, ids, scores, near):
    """Count close choices using the gap. Tolerance does not define identity or the winner."""
    shape = x.shape[:-1]
    require(ids.shape == scores.shape == (*shape, 2) and near.shape == shape and
            ids.dtype == near.dtype == np.int64 and scores.dtype == np.float64 and
            np.isfinite(scores).all(), "top two layout")
    require(((ids >= 0) & (ids < len(canonical))).all() and np.array_equal(canonical[ids], ids)
            and (ids[..., 0] != ids[..., 1]).all(), "distinct, canonical ordinary IDs")
    gaps = scores[..., 0] - scores[..., 1]
    require((gaps >= 0).all() and ((near >= 0) & (near < CLASSES)).all() and
            np.array_equal(near > 0, gaps <= ATOL), "reported near-class counts")
    d = table.shape[1]
    q = torch.as_tensor(x).reshape(-1, d)
    winners = torch.from_numpy(ids.reshape(-1, 2))
    measured = []
    for a, b in zip(q.split(128), winners.split(128), strict=True):
        u, v = a.double(), table[b].double()
        dot = (u[:, None]*v).sum(-1)
        norm = (u.square().sum(-1, keepdim=True)*v.square().sum(-1)).sqrt()
        measured.append(dot/norm)
    cpu = torch.cat(measured).numpy().reshape(scores.shape)
    error = float(np.max(np.abs(cpu - scores)))
    require(error <= ATOL, ("incorrect cosine", error))
    return dict(max_error=error, min_gap=float(gaps.min()), scores=int(scores.size)), cpu


def exact_gap(a, b):
    """All BF16 coordinates are integer multiples of 2^-133. Scale cancels in the cosine."""
    x, y = ([int(ldexp(z, 133)) for z in t.tolist()] for t in (a, b))
    aa, bb = sum(z*z for z in x), sum(z*z for z in y)
    ab = sum(u*v for u, v in zip(x, y, strict=True))
    require(aa*bb > 0 and ab > 0, "invalid close pair")
    # Rationalize 1 - dot/norm. Its numerator is an exact integer determinant.
    with localcontext() as ctx:
        ctx.prec = 80
        norm = Decimal(aa*bb).sqrt()
        gap = Decimal(aa*bb - ab*ab)/(norm*(norm+ab))
    return gap


def probes(lexical, out, table, canonical, previous):
    with np.load(lexical/"words.npz", allow_pickle=False) as words:
        pool = np.unique(words["train_ids"])
    sample = np.random.default_rng(SEED).choice(np.setdiff1d(np.arange(V), pool), 256, replace=False)
    sizes = np.bincount(canonical, minlength=V)[canonical]
    require(len(pool) == 81 and np.all(sizes[pool] == 1) and
            not np.any(pool == np.roll(pool, 1)), "training token controls")
    doc = load(out/"probe.json")
    result = {}
    for name, ids in (("known", pool), ("unseen", sample)):
        ref, saved = previous[name], doc[name]
        n = len(ids)
        require(ref["ids"] == saved["ids"] == ids.tolist() and ref["n"] == n and
                ref["ambiguous"] == int((sizes[ids] > 1).sum()), (name, "F641 probe membership"))
        failures = {r["id"] for r in ref["failures"]}
        require(failures == (FAILED if name == "unseen" else set()) and
                failures <= set(ids) and ref["exact"] == n-len(failures), "F641 blocked cases")
        top = np.stack((saved["winners"], saved["runners"]), axis=-1)
        scores, near = np.asarray(saved["scores"]), np.asarray(saved["near"])
        detail, cpu = verify_pair(table, canonical, table[ids], top, scores, near)
        literal = int((ids == top[:,0]).sum())
        require(np.array_equal(top[:,0], canonical[ids]) and saved["literal"] == literal and
                np.all(top[:,0] != np.roll(top[:,0], 1)) and
                saved["bytes"] == n and saved["changed"] == n and
                torch.equal(table[ids].view(torch.uint8), table[top[:,0]].view(torch.uint8)),
                (name, "bytes, literal ID and rolled control"))
        h = saved["direct_sha256"]
        require(h == saved["reconstructed_sha256"] and len(h) == 64 and
                bytes.fromhex(h).hex() == h, (name, "reader logit replay"))
        close = []
        for i in np.flatnonzero(near):
            winner, runner = map(int, top[i])
            a, b = table[winner], table[runner]
            gap = exact_gap(a, b)
            close.append(dict(id=int(ids[i]), winner=winner, runner=runner, near=int(near[i]),
                              fp64_gap=float(scores[i,0]-scores[i,1]),
                              cpu_gap=float(cpu[i,0]-cpu[i,1]), decimal_gap=str(gap),
                              within_threshold=gap <= Decimal("1e-12"),
                              different=int((a != b).sum()),
                              different_byte_coordinates=int((a.view(torch.int16) != b.view(torch.int16)).sum()),
                              max_abs=float((a.double()-b.double()).abs().max())))
        result[name] = dict(n=n, literal=literal, bytes=n, changed=n, **detail, near=close,
                            direct_sha256=h, reconstructed_sha256=saved["reconstructed_sha256"],
                            repaired={str(i):int(canonical[i]) for i in sorted(failures)})
    return result



def stopped(out, spec):
    proof, plan = load(out/"qualification.json"), load(spec)
    require(proof["spec_sha256"] == digest(spec) and
            plan["plan_sha256"] == digest(spec.resolve().parents[2]/plan["plan"]), "preflight plan")
    require(proof["files"].keys() == {"aliases.json","canonical.npy","probe.json"} and
            all(digest(out/f) == h for f,h in proof["files"].items()), "preflight files")
    require(not any((out/f).exists() for f in ("words.npz","rankings.npz","roundtrip.json","test.json")),
            "unexpected downstream comparison")
    rows = proof["observations"]
    measured = {(r["metric"],r["group"]):(r["value"],r["count"]) for r in rows}
    requirements = [r for section in ("input","control","measurement") for r in plan[section]]
    done, missing = {}, []
    for r in requirements:
        k = r["metric"],r["group"]
        require(r["op"] == "==" and r["limit"] == 1, "preflight criterion")
        if k[0] in ("source","text","replay"):
            missing.append("/".join(k))
        else:
            done[k] = (int(k != ("self","unseen")), r["min_count"])
    require(len(rows) == len(done) and measured == done and measured["self","unseen"] == (0,256),
            "expected only unseen self-match to fail before reader controls")
    return proof, missing


@torch.no_grad()
def run(prior, codes, books, incoming, moments, lexical, aliases, qwen, out, spec):
    torch.set_num_threads(1)
    proof, missing = stopped(out, spec)
    reader = sources(prior, codes, books, incoming, moments, lexical, aliases)
    require(reader == proof["reader"] and proof["lexical"] == F638, "frozen references")
    require(digest(qwen/"tokenizer.json") == FILES["tokenizer.json"], "Qwen tokenizer")
    tokens = load(qwen/"tokenizer.json")
    require(sorted(tokens["model"]["vocab"].values()) == list(range(V)) and
            all(t["id"] >= V for t in tokens["added_tokens"]), "ordinary IDs")
    table = source_table(qwen)
    canonical, previous = classes(table, aliases, out, proof)
    report = probes(lexical, out, table, canonical, previous)
    near = report["unseen"]["near"]
    require(not report["known"]["near"] and len(near) == 2 and report["known"]["literal"] == 81,
            "blocked self-match rows")
    files = dict(proof["files"], **{"qualification.json":digest(out/"qualification.json")})
    save(out/"audit.json", dict(files=files, stopped=True, failed="self/unseen", unmeasured=missing,
         ordinary=V, vocabulary=CLASSES, class_info=proof["class_info"], probe=report, near=near,
         threshold=ATOL, seed=SEED, reader=reader, decimals=80))
    print("F644 verified preflight stop, identical class inputs and recorded logit hashes", report)


if __name__ == "__main__":
    if len(sys.argv) != 11:
        sys.exit("usage: python -m e5_memory.canonical_audit PRIOR CODES BOOKS INCOMING MOMENTS "
                 "LEXICAL ALIASES QWEN OUT SPEC")
    run(*map(Path,sys.argv[1:]))
