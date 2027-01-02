"""F634. Admit the comparison only after recovering F619 and testing the representation."""
from pathlib import Path
import sys
import numpy as np

from .audit import load, require
from .campaign import Setup, verify
from .codes import METHODS, encode, decode, fit
from .codes_data import MANIFEST, TRANSFER, damaged, panel, pools, rank, rerank
from .model import digest


def toy():
    # Cases demanding signed extrema, exact halves, zero fallback and ties.
    x = np.zeros((2,768),np.float32)
    for name,bound in (("Byte",127),("Nibble",7)):
        x[0,:6] = [-bound,bound,-.5,.5,1.5,-1.5]
        pack = encode(x,name,{})
        require(np.array_equal(pack["scale"],np.ones(2)), "zero or extrema scale")
        if bound==127:
            require(pack["values"][0,:6].tolist()==[-127,127,0,0,2,-2],"byte sign")
        else:
            require(pack["values"][0,:3].tolist()==[0x79,0x00,0xe2],"nibble order")
    rng = np.random.default_rng(634)
    x = rng.normal(size=(128,768)).astype(np.float32)
    x /= np.linalg.norm(x,axis=1,keepdims=True)
    books,_ = fit(x,"cpu",steps=3,spherical=16,centers=8)
    blank = np.zeros_like(x)
    blank[:,5] = 1
    tied,_ = fit(blank,"cpu",steps=2,spherical=16,centers=8)
    require(all(np.isfinite(arr).all() for arr in tied.values()) and
            np.allclose(tied["coarse"],blank[:16]),"empty centers")
    require(np.all(encode(blank,"ID",tied)["id"]==0) and
            np.all(encode(blank,"PQ",tied)["codes"]==0),"first tie")
    y = rng.normal(size=(7,768)).astype(np.float32)
    y /= np.linalg.norm(y,axis=1,keepdims=True)
    original = y.copy()
    ids = (y.astype(float)@books["coarse"].astype(float).T).argmax(1)
    all_payloads = {k:encode(y,k,books) for k in METHODS}
    # The decoder only receives its own bytes and the codebooks.
    y.fill(np.nan)
    for k,payload in all_payloads.items():
        recovered = decode(payload,k,books)
        require(recovered.shape==original.shape and np.allclose(
            np.linalg.norm(recovered,axis=1),1,atol=1e-6),("reconstruction",k))
        if k.startswith("ID"):
            require(np.array_equal(payload["id"],ids), "nearest center")
        if k.endswith("PQ"):
            residual = k=="IDPQ"
            src = original-books["coarse"][ids] if residual else original
            book = books["residual" if residual else "pq"]
            dif = src.reshape(len(src),32,1,-1).astype(float)-book[None].astype(float)
            nearest = (dif**2).sum(3).argmin(2)
            require(np.array_equal(payload["codes"],nearest),"product code")
        if k=="Raw":
            require(np.array_equal(recovered,original),"lossless")
    return len(books),len(all_payloads)


def qualify(work,ref,out,spec):
    out.mkdir(exist_ok=True,parents=True)
    gate = Setup(out,spec)
    x,q,pos,article,flat = panel(work,ref)
    meta = load(work/"manifest.json")
    prior = set()
    for split in ("train","dev","test"):
        file = work/f"{split}.npz"
        require(digest(file)==meta["files"][file.name],"split hash")
        with np.load(file) as data:
            a = set(data["article"])
            require(not a.intersection(prior),"split overlap")
            prior.update(a)
            if split=="train":
                train = data["x"]
                require(train.shape==(22530,768) and train.dtype==np.float32 and
                        np.allclose(np.linalg.norm(train,axis=1),1,atol=1e-5),"training vectors")
    for k,count in zip(("train","passages","articles","queries"),
                       (len(train),len(x),len(set(article)),len(q))):
        gate.passed("sources",k,count)
    archives = pools(x,pos,confirm=True)
    gate.passed("pools","archives",len(archives))
    gate.passed("pools","questions",sum(len(r) for _,r in archives))
    gold = decode(encode(x,"Raw",{}),"Raw",{})
    require(gold.tobytes()==x.tobytes() and np.array_equal(x[np.arange(len(x))],gold),"raw lookup")
    gate.passed("reference","raw",len(gold))
    result,tied = rank(gold,q,archives)
    require(np.array_equal(flat,result[:,:4]) and
            np.array_equal(flat,rerank(x,q,result,archives)), "original ranking")
    correct = int((result[:,:4]==pos[:,None]).any(1).sum())
    require(correct==8154 and correct>=.9*len(q),"known hits")
    gate.passed("reference","matches",len(q))
    gate.passed("reference","hits",correct)
    wrong = rank(gold,damaged(q,article[pos]),archives)[0]
    bad = int((wrong[:,:4]==pos[:,None]).any(1).sum())
    print("original, rotated",correct,bad,flush=True)
    require(bad<=.05*len(q),"inadequate damage")
    gate.passed("damage","cues",len(q))
    n,m = toy()
    for k,t in (("scales",2),("product",32),("spherical",1),("empty",1)):
        gate.passed("codecs",k,t)
    gate.passed("exercise","fits",n)
    gate.passed("exercise","codecs",m)
    gate.finish(manifest=MANIFEST,transfer=TRANSFER,hits=correct,rotated=bad,
                ties=int(tied.sum()),pools=[len(v) for _,v in archives])


if __name__=="__main__":
    work,ref,out,spec = map(Path,sys.argv[2:])
    if sys.argv[1]=="check":
        qualify(work,ref,out,spec)
    else:
        require(sys.argv[1]=="verify","action")
        require(verify(out,spec)["manifest"]==MANIFEST,"different data")
        panel(work,ref)
