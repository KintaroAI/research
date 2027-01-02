"""F634. Price each actual code payload. Evaluate before and after reopening originals."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from .audit import require, load, save
from .campaign import verify
from .codes import METHODS, encode, decode
from .codes_data import panel, pools, rank, rerank
from .graph_score import paired
from .model import digest

ALL = (*METHODS,"Broken")
PREVIOUS = {"IDPQ":"PQ","IDByte":"Byte","IDNibble":"Nibble"}
SIZE = dict(Raw=3072,ID=2,Byte=772,Nibble=388,IDByte=774,IDNibble=390,
            PQ=32,IDPQ=34,Broken=774)


def books_at(out):
    require(digest(out/"books.npz")==load(out/"fit.json")["sha256"],"changed codebook")
    with np.load(out/"books.npz",allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def book_bytes(name,books):
    size = books["coarse"].nbytes if name.startswith("ID") else 0
    if name.endswith("PQ"):
        size += books["pq" if name=="PQ" else "residual"].nbytes
    return size


def compress(x,name,books):
    method = "IDByte" if name=="Broken" else name
    payload = encode(x,method,books)
    if name=="Broken":
        for v in ("values","scale"):
            payload[v] = np.roll(payload[v],1,axis=0)
    return payload,method


def distinct(payload):
    encoded = np.concatenate([v.reshape(len(v),-1).view(np.uint8) for v in payload.values()],1)
    sizes = np.unique(encoded,axis=0,return_counts=True)[1]
    freq = sizes/sizes.sum()
    return dict(distinct=len(freq),largest=int(sizes.max()),
                effective=float(np.exp(-np.sum(freq*np.log(freq)))))


def measure(out,books,x,q,archives,name):
    start = perf_counter()
    payload,method = compress(x,name,books)
    encode_s = perf_counter()-start
    path = out/f"{name}.npz"
    require(not path.exists(),"fresh payloads required")
    np.savez(path,**payload)
    with np.load(path,allow_pickle=False) as z:
        p = {k:z[k] for k in z.files}
    require(all(p[k].tobytes()==v.tobytes() for k,v in payload.items()),"round trip")
    start = perf_counter()
    y = decode(p,method,books)
    decode_s = perf_counter()-start
    require(x.shape==y.shape and np.allclose(np.linalg.norm(y,axis=1),1,atol=1.e-5),"decode")
    similarity = np.einsum("ij,ij->i",x,y,dtype=np.float64)
    cost = sum(v.nbytes for v in p.values())
    require(cost==SIZE[name]*len(x),"payload size")
    dictionary = book_bytes(method,books)
    start = perf_counter()
    ids,ties = rank(y,q,archives)
    ranking_s = perf_counter()-start
    start = perf_counter()
    reopened = rerank(x,q,ids,archives)
    rerank_s = perf_counter()-start
    return ids,reopened,dict(
        payload=cost,per_window=SIZE[name],dictionary=dictionary,
        total=cost+dictionary,bytes_on_disk=path.stat().st_size,cache_bytes=y.nbytes,
        smaller_at=None if name=="Raw" else 1+dictionary//(SIZE["Raw"]-SIZE[name]),
        encode_s=encode_s,decode_s=decode_s,ranking_s=ranking_s,rerank_s=rerank_s,
        coarse_dots=4096*len(x) if method.startswith("ID") else 0,
        subspace_dots=32*256*len(x) if method.endswith("PQ") else 0,
        ties=int(ties.sum()),mean_cos=float(similarity.mean()),min_cos=float(similarity.min()),
        **distinct(p))


def compare(ranks,flat,pos,article):
    reference = (flat==pos[:,None]).any(1)
    interval = paired([dict(article=int(k)) for k in article[pos]],np.arange(len(pos)),seed=634)
    hit = {m:(ranks[m][:,:4]==pos[:,None]).any(1) for m in ALL}
    result = {}
    for name in ALL:
        top = ranks[name]
        fine = ranks[name+"_exact"]
        ok = hit[name]
        final = (fine==pos[:,None]).any(1)
        reached = (top==pos[:,None]).any(1)
        require(np.array_equal(reached&reference,final&reference),"rerank ceiling")
        kept = int((ok&reference).sum())
        baseline = PREVIOUS.get(name,"Raw")
        result[name] = dict(
            hits4=int(ok.sum()),hits8=int((top[:,:8]==pos[:,None]).any(1).sum()),
            hits16=int(reached.sum()),kept=kept,lost=int((~ok&reference).sum()),
            gained=int((ok&~reference).sum()),passed=kept>=7339,
            overlap=int((top[:,:4,None]==flat[:,None,:]).any(2).sum()),
            rerank=int(final.sum()),rerank_kept=int((final&reference).sum()),
            retention=interval(ok,reference),compared_with=baseline,
            delta=interval(ok.astype(int)-hit[baseline],reference))
    return result


def run(work,ref,out,spec):
    verify(out,spec)
    x,q,pos,articles,flat = panel(work,ref)
    archives = pools(x,pos)
    books = books_at(out)
    ranks,details = {},{}
    for name in ALL:
        ranks[name],ranks[name+"_exact"],details[name] = measure(out,books,x,q,archives,name)
        print(name,"bytes",details[name]["total"],"distinct",details[name]["distinct"],flush=True)
    require(np.array_equal(ranks["Raw"][:,:4],flat),"reference changed")
    metrics = compare(ranks,flat,pos,articles)
    for name,m in metrics.items():
        m.update(details[name])
        print(name,m["hits4"],m["kept"],m["rerank_kept"],m["delta"],flush=True)
    np.savez(out/"ranks.npz",**ranks)
    paths = [f"{m}.npz" for m in ALL]+["ranks.npz","books.npz","fit.json"]
    save(out/"summary.json",dict(methods=metrics,windows=len(x),queries=len(q),exact=8154,
            articles=len(set(articles)),comparisons_per_method=len(q)*1024,
            added_for_rerank=len(q)*16,draws=20000,seed=634,
            files={path:digest(out/path) for path in paths}))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
