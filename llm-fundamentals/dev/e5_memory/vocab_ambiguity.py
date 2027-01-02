"""F641. Reproduce a failed self-match and check every embedding for exact aliases."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open
import torch

from memory_reader import Reader
from .audit import require, load, save
from .model import digest
from .read_path import configure
from .vocab_gate import SIZE, bank, fixtures, sources


def classes(rows):
    """Check byte equality within every bucket, then verify with independent sorting."""
    groups = defaultdict(list)
    for i,x in enumerate(rows):
        groups[sha256(x).digest()].append(i)
    primary = np.arange(len(rows),dtype=np.int64)
    for ids in groups.values():
        if len(ids)>1:
            require(np.all(rows[ids]==rows[ids[0]]),"row digest collision")
            primary[ids] = ids[0]
    raw = rows.view(np.dtype((np.void,rows.shape[1]))).ravel()
    _,index,inverse = np.unique(raw,return_index=True,return_inverse=True)
    require(np.array_equal(index[inverse.ravel()],primary),"independent class counts")
    return primary,dict(sorted(Counter(map(len,groups.values())).items()))


def original(qwen):
    key = "model.embed_tokens.weight"
    filename = load(qwen/"model.safetensors.index.json")["weight_map"][key]
    with safe_open(qwen/filename,framework="pt",device="cpu") as f:
        source = f.get_tensor(key)[:SIZE].contiguous()
    require(source.shape==(SIZE,2048) and source.dtype==torch.bfloat16,"reader inputs")
    return source


@torch.no_grad()
def audit(prior,codes,books,incoming,moments,lexical,qwen,out,spec):
    configure()
    fixtures()
    info = sources(prior,codes,books,incoming,moments,lexical)
    reader = Reader(qwen)
    require(reader.info==info,"reader")
    v = bank(reader,qwen)
    x = original(qwen)
    require(torch.equal(reader.embed.weight[:SIZE].cpu(),x),"archive equals deployed table")
    rows = x.view(torch.uint8).numpy()
    primary,counts = classes(rows)
    mass = np.bincount(primary,minlength=SIZE)
    pool = np.unique(np.load(lexical/"words.npz")["train_ids"])
    sample = np.random.default_rng(641).choice(np.setdiff1d(np.arange(SIZE),pool),256,replace=False)
    require(len(pool)==81 and len(sample)==256,"cases")
    data = {}
    for label,ids in (("known",pool),("unseen",sample)):
        q = torch.as_tensor(ids,device="cuda")
        found,scores,near = v.search(reader.embed(q).float())
        selected = found[:,0].cpu().numpy()
        tied = near.cpu().numpy()
        bad = []
        for i in np.flatnonzero((ids!=selected)|(tied!=0)):
            a,b = int(ids[i]),int(selected[i])
            exact = x[a].double()
            other = x[b].double()
            cosine = float(torch.nn.functional.cosine_similarity(exact,other,dim=0))
            bad.append(dict(id=a,winner=b,runner=int(found[i,1]),scores=scores[i].tolist(),
                            near_others=int(tied[i]),different=int((exact!=other).sum()),
                            cosine64=cosine,class_size=int(mass[primary[a]]),first=int(primary[a])))
        data[label] = dict(ids=ids.tolist(),winners=selected.tolist(),failures=bad,
                           exact=int((ids==selected).sum()),n=len(ids),
                           ambiguous=int((mass[primary[ids]]>1).sum()))
        if label=="known":
            require(not bad and not np.any(selected==np.roll(pool,1)),"known token controls")
        print(label,len(ids),"exact",data[label]["exact"],"failed",len(bad),bad,flush=True)
    np.save(out/"canonical.npy",primary)
    result = dict(class_histogram=counts,unique=len(np.unique(primary)),tokens=SIZE,
                  multiple=int(np.sum(mass>1)),affected=int(np.sum(mass[mass>1])),
                  sample=data,bytes_sha256=sha256(rows).hexdigest(),
                  canonical_sha256=digest(out/"canonical.npy"),vocabulary=v.info)
    save(out/"aliases.json",result)
    require(data["unseen"]["failures"],"original block no longer reproduced")
    observations = [dict(metric=k,group=g,count=n,value=1) for k,g,n in (
        ("mechanics","tie",1),("mechanics","invalid",2),("self","known",81),
        ("self","shift",81),("bank","open",SIZE),("bank","pool",81))]
    observations.append(dict(metric="self",group="unseen",count=256,
                             value=(256-len(data["unseen"]["failures"]))/256))
    save(out/"qualification.json",dict(spec_sha256=digest(spec),observations=observations,
         files={"aliases.json":digest(out/"aliases.json"),"canonical.npy":digest(out/"canonical.npy")},
         stopped="Token self-recovery failed. Remaining controls and main comparison not run."))
    print("Distinct embeddings",result["unique"],"shared groups",result["multiple"],
          "IDs in shared groups",result["affected"])


if __name__=="__main__":
    audit(*map(Path,sys.argv[1:]))
