"""F634 CPU check using the saved payloads and independent F619 archive reconstruction."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

from .campaign import verify
from .graph_audit import digest, load


MANIFEST = "df9478b01097f0df9d178f2a52b753dd4d5f679e30461aeb8258c5b8b4d13f16"
TRANSFER = "7e5d39c68f6c1848386d258f28667eee6680c77e452fd8edb81d60b8c28078de"
WIDTH = dict(Raw=3072, ID=2, Byte=772, Nibble=388, IDByte=774, IDNibble=390,
             PQ=32, IDPQ=34, Broken=774)
MATCH = dict(IDByte="Byte", IDNibble="Nibble", IDPQ="PQ")


def check(ok, where):
    if not ok:
        raise ValueError(f"F634 audit mismatch at {where}")


def units(x, shape, name):
    check(x.dtype == np.float32 and x.shape == shape and
          np.all(np.abs(np.einsum("ij,ij->i", x, x, dtype=np.float64)-1) < 2.e-5), name)


def inputs(work, ref):
    check(digest(work/"manifest.json") == MANIFEST, "F619 manifest")
    meta = load(work/"manifest.json")
    for f in ("train.npz", "dev.npz", "test.npz"):
        check(digest(work/f) == meta["files"][f], f)
    check(digest(ref/"transfer.npz") == TRANSFER, "F619 reference")
    articles = np.random.default_rng(619).permutation(442)
    with np.load(work/"train.npz", allow_pickle=False) as z:
        units(z["x"], (22530, 768), "training vectors")
        check(set(z["article"]) == set(articles[:354]), "training articles")
    with np.load(work/"test.npz", allow_pickle=False) as z:
        x, q, pos, owner = (z[k] for k in ("x", "q", "pos", "article"))
    units(x, (2654, 768), "evaluation vectors")
    units(q, (8439, 768), "questions")
    check(pos.dtype == np.int64 and pos.shape == (len(q),) and
          np.array_equal(np.unique(pos), np.arange(len(x))) and owner.shape == (len(x),)
          and set(owner[pos]) == set(articles[398:]), "evaluation support and article coverage")
    with np.load(ref/"transfer.npz", allow_pickle=False) as z:
        flat = z["flat"]
    check(flat.dtype == np.int64 and flat.shape == (len(q), 4) and
          (flat == pos[:, None]).any(1).sum() == 8154, "F619 complete hits")
    return x, q, pos, owner[pos], flat


def archive(path):
    with np.load(path, allow_pickle=False) as z:
        check(len(set(z.files)) == len(z.files), (path, "duplicate arrays"))
        return {k: z[k] for k in z.files}


def dictionaries(out):
    path = out/"books.npz"
    check(load(out/"fit.json")["sha256"] == digest(path), "fit hash")
    books = archive(path)
    check(set(books) == {"coarse", "pq", "residual"}, "book coverage")
    units(books["coarse"], (4096, 768), "spherical centers")
    for k in ("pq", "residual"):
        b = books[k]
        check(b.shape == (32, 256, 24) and b.dtype == np.float32 and np.isfinite(b).all(), k)
    return books


def assignments(x, books, pool):
    """Verify the nearest index independently, in original passage order."""
    centers = books["coarse"].astype(np.float64)
    def coarse(rows):
        return (rows.astype(np.float64) @ centers.T).argmax(1)
    ids = np.concatenate(list(pool.map(coarse, np.array_split(x, 32))))
    residual = x-books["coarse"][ids]

    def product(name, source):
        def nearest(j):
            part = source[:, 24*j:24*(j+1)].astype(np.float64)
            code = books[name][j].astype(np.float64)
            # The common input norm is included so ties use the prescribed arithmetic.
            costs = (np.square(part).sum(1)[:, None] + np.square(code).sum(1)
                     - 2*(part @ code.T))
            return costs.argmin(1)
        return np.column_stack(list(pool.map(nearest, range(32))))
    return ids, residual, product("pq", x), product("residual", residual)


def unpack(values):
    """Two's complement. Each byte holds the earlier coordinate in its low bits."""
    pair = np.stack((values % 16, values // 16), axis=-1).reshape(len(values), -1)
    return ((pair.astype(np.int16)+8) % 16 - 8).astype(np.int8)


def payload(name, data, x, expected):
    ids, residual, pq, rpq = expected
    keys = set()
    if name == "Raw":
        keys.add("raw")
        v = data["raw"]
        check(v.shape == x.shape and v.dtype == x.dtype and v.tobytes() == x.tobytes(), name)
    if name.startswith("ID") or name == "Broken":
        keys.add("id")
        check(data["id"].dtype == np.uint16 and np.array_equal(data["id"], ids), (name, "ID"))
    if name.endswith("PQ"):
        keys.add("codes")
        check(data["codes"].dtype == np.uint8 and
              np.array_equal(data["codes"], pq if name == "PQ" else rpq), (name, "subcodes"))
    if name.endswith(("Byte", "Nibble")) or name == "Broken":
        keys.update(("scale", "values"))
        target = residual if "id" in keys else x
        if name == "Broken":
            target = target[np.arange(len(x))-1]
        packed = name.endswith("Nibble")
        bound = 7 if packed else 127
        scale = np.abs(target).max(1)/np.float32(bound)
        scale[scale == 0] = 1
        check(data["scale"].dtype == np.float32 and np.array_equal(scale, data["scale"]),
              (name, "scale"))
        v = data["values"]
        check(v.dtype == (np.uint8 if packed else np.int8) and
              v.shape == (len(x), 384 if packed else 768), (name, "integer format"))
        check(np.array_equal(unpack(v) if packed else v, np.rint(target/scale[:, None])),
              (name, "rounding or packing"))
    size = sum(v.nbytes for v in data.values())
    check(data.keys() == keys and size == len(x)*WIDTH[name], (name, "payload"))
    return size


def decode(data, books):
    """The reconstruction receives no original passage."""
    if "raw" in data:
        return data["raw"], 0
    size = 0
    if "id" in data:
        center = books["coarse"][data["id"]]
        size += books["coarse"].nbytes
    if "values" in data:
        codes = data["values"]
        if codes.dtype == np.uint8:
            codes = unpack(codes)
        v = codes * data["scale"][:, None]
    elif "codes" in data:
        b = books["residual" if "id" in data else "pq"]
        size += b.nbytes
        v = np.concatenate([c[data["codes"][:, i]] for i, c in enumerate(b)], axis=1)
    else:
        v = None
    if "id" in data:
        v = center if v is None else v + center
    u = v.astype(np.float64)
    length = np.sqrt(np.square(u).sum(1))
    u /= np.where(length > 0, length, 1)[:, None]
    return u.astype(np.float32), size


def storage(name, file, x, y, data, size, dictionary, saved):
    units(y, x.shape, (name, "decoded units"))
    freq = Counter(tuple(v[i].tobytes() for v in data.values()) for i in range(len(x)))
    prob = np.array(list(freq.values()))/len(x)
    cosine = np.einsum("ij,ij->i", x, y, dtype=np.float64)
    stats = dict(mean_cos=float(cosine.mean()), min_cos=float(cosine.min()),
                 effective=float(np.exp(-prob @ np.log(prob))))
    for k, v in stats.items():
        check(np.isclose(saved[k], v, rtol=1.e-12, atol=1.e-12), (name, k))
    return dict(payload=size, dictionary=dictionary, per_window=size//len(x),
                total=size+dictionary, cache_bytes=y.nbytes, bytes_on_disk=file.stat().st_size,
                smaller_at=None if name=="Raw" else 1+dictionary//(3072-WIDTH[name]),
                coarse_dots=4096*len(x) if "id" in data else 0,
                subspace_dots=8192*len(x) if "codes" in data else 0,
                distinct=len(freq), largest=max(freq.values()), compared_with=MATCH.get(name, "Raw"))


def pools(n, pos, size=1024):
    perm = np.random.default_rng(621).permutation(n)
    source = np.empty(n, dtype=int)
    source[perm] = np.arange(n)
    samples = np.resize(perm, ((n+size-1)//size, size))
    for j, ids in enumerate(samples):
        rows = np.flatnonzero(source[pos]//size == j)
        check(len(rows) and len(set(ids)) == size and np.array_equal(
              ids[source[pos[rows]] % size], pos[rows]), (j, "archive membership"))
        yield ids, rows


def rerun(keys, q, pos, ranks, pool, size=1024):
    """Sort the entire pool by each method. Filter the raw sort for each rerank."""
    check(set(ranks) == {a+k for a in keys for k in ("", "_exact")}, "rank coverage")
    for k, r in ranks.items():
        check(r.dtype.kind in "iu" and r.shape == (len(q), 4 if k.endswith("_exact") else 16),
              (k, "rank format"))
    ties = dict.fromkeys(keys, 0)
    counts = []
    for ids, rows in pools(len(keys["Raw"]), pos, size):
        counts.append(len(rows))
        vectors = {k: x[ids] for k, x in keys.items()}
        def batch(index):
            cue = q[index]
            tally = {}
            for name in ("Raw", *(k for k in vectors if k != "Raw")):
                x = vectors[name]
                scores = np.einsum("ik,jk->ji", x, cue, dtype=np.float64, optimize=False)
                ranking = np.lexsort((np.broadcast_to(np.arange(size), scores.shape), -scores))
                if name == "Raw":
                    exact = ranking
                top = ranking[:, :16]
                boundary = np.take_along_axis(scores, top[:, 3:5], axis=1)
                tally[name] = int((boundary[:, 0] == boundary[:, 1]).sum())
                check(np.array_equal(ids[top], ranks[name][index]), (name, index[0], "top 16"))
                chosen = np.zeros(scores.shape, dtype=bool)
                np.put_along_axis(chosen, top, True, axis=1)
                filtered = exact[np.take_along_axis(chosen, exact, axis=1)].reshape(-1, 16)
                check(np.array_equal(ids[filtered[:, :4]], ranks[name+"_exact"][index]),
                      (name, index[0], "rerank"))
            return tally
        for part in pool.map(batch, (rows[i:i+96] for i in range(0, len(rows), 96))):
            for name, value in part.items():
                ties[name] += value
    check(sum(counts) == len(q), "coverage")
    return ties, counts


def recount(pos, articles, ranks, flat, ties, sizes, summary):
    check(np.array_equal(ranks["Raw"][:, :4], flat), "F619 exact rankings")
    exact = (flat == pos[:, None]).any(1)
    labels, by = np.unique(articles, return_inverse=True)
    check(len(labels) == 44, "article coverage")
    counts = np.random.default_rng(634).multinomial(44, [1/44]*44, size=20000)
    def per_article(mask):
        return np.bincount(by, weights=mask, minlength=44)
    total = counts @ per_article(exact)
    check(total.min() > 0, "empty draw")
    def estimate(mask):
        values = mask*exact
        sample = (counts @ per_article(values))/total
        return dict(point=float(values.sum()/exact.sum()), articles=44,
                    ci95=np.percentile(sample, [2.5, 97.5]).tolist())
    wins = {k: (ranks[k][:, :4] == pos[:, None]).any(1) for k in sizes}
    methods = {}
    for name, size in sizes.items():
        top = ranks[name]
        hit = wins[name]
        eight = (top[:, :8] == pos[:, None]).any(1)
        sixteen = (top == pos[:, None]).any(1)
        after = (ranks[name+"_exact"] == pos[:, None]).any(1)
        check(np.array_equal(exact & sixteen, exact & after), (name, "rerank ceiling"))
        overlap = int((flat[:, :, None] == top[:, None, :4]).sum())
        kept = int((exact & hit).sum())
        item = dict(**size, hits4=int(hit.sum()), hits8=int(eight.sum()), hits16=int(sixteen.sum()),
                    kept=kept, lost=int((exact & ~hit).sum()), gained=int((hit & ~exact).sum()),
                    rerank=int(after.sum()), rerank_kept=int((exact & after).sum()),
                    passed=kept >= 7339, overlap=overlap, ties=ties[name])
        saved = summary["methods"][name]
        for k, v in item.items():
            check(saved[k] == v, (name, k, v))
        base = wins[MATCH.get(name, "Raw")]
        for k, ci in (("retention", estimate(hit)), ("delta", estimate(hit.astype(int)-base))):
            target = saved[k]
            check(target["point"] == ci["point"] and target["articles"] == 44 and
                  np.allclose(target["ci95"], ci["ci95"], rtol=0, atol=1.e-12), (name, k))
            item[k] = ci
        methods[name] = item
    return methods


def run(work, ref, out, spec):
    gate = verify(out, spec)
    check(gate["manifest"] == MANIFEST and gate["transfer"] == TRANSFER, "admitted files")
    x, q, pos, articles, flat = inputs(work, ref)
    books = dictionaries(out)
    ranks = archive(out/"ranks.npz")
    summary = load(out/"summary.json")
    check(summary["methods"].keys() == WIDTH.keys(), "codec coverage")
    counts = dict(windows=len(x), queries=len(q), exact=8154, articles=44, draws=20000,
                  seed=634, comparisons_per_method=len(q)*1024, added_for_rerank=len(q)*16)
    check(all(summary[k] == v for k,v in counts.items()), "comparison metadata")
    sizes, keys, hashes = {}, {}, {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        expected = assignments(x, books, pool)
        for name in WIDTH:
            file = out/(name+".npz")
            hashes[file.name] = digest(file)
            data = archive(file)
            size = payload(name, data, x, expected)
            keys[name], dictionary = decode(data, books)
            sizes[name] = storage(name, file, x, keys[name], data, size, dictionary,
                                  summary["methods"][name])
        ties, counts = rerun(keys, q, pos, ranks, pool)
    check(gate["pools"] == counts and gate["ties"] == ties["Raw"], "qualified pools")
    methods = recount(pos, articles, ranks, flat, ties, sizes, summary)
    hashes.update({k:digest(out/k) for k in ("ranks.npz", "books.npz", "fit.json")})
    check(hashes == summary["files"], "files changed since scoring")
    hashes["summary.json"] = digest(out/"summary.json")
    audit = dict(methods=methods, questions_per_archive=counts, questions=len(q), files=hashes)
    (out/"audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False)+"\n")
    print("F634 verified decoded rankings and exact reranks", len(methods), counts)


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit("usage: python -B -m e5_memory.codes_audit WORK REF OUT SPEC")
    run(*map(Path, sys.argv[1:]))
