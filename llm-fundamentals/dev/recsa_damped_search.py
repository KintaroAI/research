"""F577. Query every position on the same device and in the same batches as F558."""
import numpy as np
import torch
from recsa_gridindex import retrieve,fixed
from recsa_contstory import EQ
from recsa_locator import embed
from recsa_continuous import join
from subword_common import fingerprint


@torch.no_grad()
def batch(model,x,check=False):
    assert len(x)==32 and torch.cuda.current_device()==1
    prepared = [fixed(line) for line in x]
    pos,key,q = map(np.stack,zip(*prepared))
    k = embed(model,key.reshape(-1,48),0)[0].cpu().numpy().reshape(32,1024,-1)
    # Retain F558's exact launch geometry on the shared four queries.
    queries = np.empty((32,128,128),dtype=k.dtype)
    phase = np.arange(128)%32==0
    for subset in (phase,~phase):
        ids = q[:,subset].reshape(-1,32)
        queries[:,subset] = embed(model,ids,1)[0].cpu().numpy().reshape(32,-1,128)
    results = []
    for i,(p,v,h) in enumerate(zip(pos,k,queries,strict=True)):
        r = retrieve(p,v,h,check and i==0)
        r['old_hash'] = fingerprint(h[::32])
        results.append(r)
    return {name:np.stack([row[name] for row in results]) for name in results[0]},k[0],queries[0]


def reference(old,records,s):
    for prev,key in [('key_hash','key_hash'),('query_hash','old_hash')]:
        EQ(old[prev][s],records[key])
    EQ(old['address'][s],records['at'][:,::32])
    EQ(records['work'],126)


def panel_search(model,x,old):
    rows,example = [],{}
    with torch.cuda.device(1):
        for i in range(0,len(x),32):
            sl = slice(i,i+32)
            entries,k,q = batch(model,x[sl])
            reference(old,entries,sl)
            rows.append(entries)
            if i%256==0:
                example['key'+str(i)] = k.copy()
                example['query'+str(i)] = q.copy()
            if (i+32)%512==0:
                print('indexed',i+32,flush=True)
    return dict(join(rows),**example)
