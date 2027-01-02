"""Direct text and continuous event injection into the same frozen Qwen context."""
import time
import numpy as np
import torch
import torch.nn.functional as F

from memory_reader import START,END
from .audit import require
from .read_cases import BASIC, SOFT, POSITIONS, CONST
from .read_scores import report

BATCH = 64


def configure():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(627)


def best(logits):
    scores,ids = logits.topk(2,dim=1)
    require(torch.isfinite(logits).all().item(),"nonfinite Qwen output")
    return scores,ids,torch.where(scores[:,0]>scores[:,1],ids[:,0],-1)


def scaffold(ids):
    variable = tuple(j for j,col in enumerate(ids.T) if len(set(col.tolist()))>1)
    constants = {j:int(col[0]) for j,col in enumerate(ids.T) if j not in variable}
    require(ids.shape==(2688,8) and variable==POSITIONS and constants==CONST,"training syntax")
    return constants


def lexical(slots,table,ids):
    """Only training tokens that occurred in each position enter the diagnostic."""
    output = []
    for j,pos in enumerate(POSITIONS):
        vocab = table[np.searchsorted(np.unique(ids),np.unique(ids[:,pos]))]
        sims = F.normalize(slots[:,j])@F.normalize(vocab).T
        output.append(vocab[sims.argmax(1)])
    return torch.stack(output,dim=1)


def assemble(slots,table,train_ids):
    const = scaffold(train_ids)
    vocab = np.unique(train_ids)
    return torch.stack([slots[:,POSITIONS.index(j)] if j in POSITIONS else
                        table[np.searchsorted(vocab,const[j])].expand(len(slots),-1)
                        for j in range(8)],dim=1).bfloat16()


def score_batch(reader, inputs, reference=None):
    logits = reader.logits(inputs.contiguous())
    if reference is not None:
        by_id = reader.net(input_ids=reference.contiguous(),logits_to_keep=1,use_cache=False).logits[:,-1]
        require(torch.equal(logits,by_id.float()),"logit substitution")
    scores,ids,winners = best(logits)
    strings = reader.tokenizer.batch_decode(winners.clamp_min(0).cpu()[:,None].tolist())
    return [(None if win<0 else name, [i,v])
            for win,name,i,v in zip(winners.tolist(),strings,ids.tolist(),scores.tolist(),strict=True)]


def answer(reader,rows,arm,first,last,records,reference=None):
    t = time.perf_counter()
    addresses = None
    if records is not None:
        addresses = torch.tensor([r["address"][arm] for r in rows], device=first.device)
    for start in range(0,len(rows),BATCH):
        s = slice(start,start+BATCH)
        middle = [] if records is None else [records[addresses[s]]]
        inputs = torch.cat([first[s],*middle,last[s]],1)
        ids = None if reference is None else reference[s]
        for r,(result,details) in zip(rows[s],score_batch(reader,inputs,ids),strict=True):
            r.setdefault("pred",{})[arm] = result
            r.setdefault("top",{})[arm] = details
    elapsed = time.perf_counter()-t
    print(arm,len(rows),inputs.shape[1],round(elapsed,2),"s",flush=True)
    return dict(positions=inputs.shape[1],seconds=elapsed)


@torch.no_grad()
def evaluate(reader, rows, event_ids, task, soft=None, nearest=None):
    start = reader.tokens([START])
    end = reader.tokens([r["suffix"]+END for r in rows])
    raw = reader.tokens([START+r["event"]+"\n"+r["suffix"]+END for r in rows])
    positions = [r["address"]["Text"] for r in rows]
    ids = torch.as_tensor(event_ids,device="cuda")
    query = start.expand(len(rows),-1)
    require(torch.equal(torch.cat([query,ids[positions],end],1),raw),"token boundary")
    for word in set(r["gold"] for r in rows):
        reader.single(word)
    first,last = reader.embed(query),reader.embed(end)
    text = reader.embed(ids)
    times = {}
    for arm in BASIC:
        times[arm] = answer(reader,rows,arm,first,last,None if arm=="Empty" else text,
                            raw if arm=="Text" else None)
    check = report(rows,task,False)
    print("original",task,check["scores"]["Text"],check["qualified"],flush=True)
    if soft is not None and check["qualified"]:
        for arm in SOFT:
            times[arm] = answer(reader,rows,arm,first,last,nearest if arm=="Nearest" else soft)
        check = report(rows,task,True)
        stride = 4 if task=="owner" else 16
        require(all(r["pred"]["Reverse"]==rows[i^stride]["pred"]["Soft"]
                    for i,r in enumerate(rows)),"actor reversal")
        print("recalled",task,check["scores"]["Soft"],check["passed"],flush=True)
    check["timing"] = times
    return check
