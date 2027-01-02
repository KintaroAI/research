"""F625 open-memory comparison. Exact replay of F621 A/C/H/L precedes interpretation."""
from pathlib import Path
import sys

from .audit import load, require
from .latent_fit import TRAIN
from .middle_open import run
from .repair import builders, frozen, reference
from .trial_open import History
from .verify_flat import check

REFS = ("A","C","H","L")
ARMS = (*REFS,*TRAIN)


def original():
    old = builders()
    return {a:old[a] for a in REFS}


def models(out):
    result = original()
    meta,base = load(out/"training.json"),reference()
    require(all(meta[k]==base[k] for k in ("manifest","stream_sha256","steps","seed")) and
            tuple(meta["arms"])==TRAIN, "incomplete training or changed stream")
    for name in TRAIN:
        result[name] = frozen(out,name,meta).encode
    return result


def parity(row, old):
    check(row,{k:v for k,v in old.items() if k!="arms"},"F621 question")
    for a in REFS:
        before,now = old["arms"][a],row["arms"][a]
        check(now,{k:v for k,v in before.items() if k not in ("retrieval_ms","query_ms")},
              (a,row["case"],"F621 full trace"))


if __name__=="__main__":
    sources,out = map(Path,sys.argv[1:])
    run(sources,out,History,parity,lambda:models(out),REFS,ARMS)
