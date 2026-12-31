"""Recreate the initial discrepancy between the cached and streamed projections."""
import sys
from pathlib import Path
import torch
from memory_reader import Reader,save
from memory_fingerprints import Encoder,selector
from memory_history import Catalog,FORMS,METHODS,MAX


@torch.no_grad()
def check(model,data,out):
    reader=Reader(model)
    catalog=Catalog(True)
    encoder=Encoder(reader,selector(data),catalog)
    ops=catalog.stream(MAX)
    ids=sorted({k for w,_,_,_,x,y,_,_ in ops.tolist() for k in (w,w^1,x,y)})
    sample=[(f,i) for w,k,_,_,x,y,_,_ in ops[:1024].tolist()
            for f,i in ((0,w),(0,w^1),(k,x),(k,y))]
    index={x:i for i,x in enumerate(ids)}
    counts={}
    for dtype in (torch.float32,torch.float64):
        encoder.planes=encoder.planes.to(dtype)
        cached=[encoder.encode([catalog.text(i,f) for i in ids]) for f in FORMS]
        fresh=encoder.encode([catalog.text(i,FORMS[f]) for f,i in sample],batch=64)
        counts[str(dtype)]={m:sum(cached[f][m][index[i]]!=v for (f,i),v in zip(sample,fresh[m],strict=True))
                            for m in METHODS}
    assert sum(counts["torch.float64"].values())==0
    print(counts)
    save(Path(out)/"precision.json",counts)


if __name__=="__main__":
    check(*sys.argv[1:])
