"""First-token reading for variable-length English passages. No persistent hidden states."""
from collections import Counter
import time

import torch

from memory_reader import START,END
from reading_cases import fingerprint


def batches(seqs,limit=6144,maximum=48):
    batch=[]
    for i in sorted(range(len(seqs)),key=lambda j:len(seqs[j])):
        length=len(seqs[i])
        if not 0<length<=limit:
            raise ValueError(f"unexpected prompt length {length}")
        if len(batch)==maximum or batch and length*(len(batch)+1)>limit:
            yield batch
            batch=[]
        batch.append(i)
    if batch:
        yield batch


def padded(seqs,pad):
    length=max(map(len,seqs))
    x=torch.tensor([[pad]*(length-len(s))+s for s in seqs],device="cuda")
    start=torch.tensor([length-len(s) for s in seqs],device="cuda")
    mask=(torch.arange(length,device=x.device)[None,:]>=start[:,None]).long()
    pos=(mask.cumsum(1)-1).clamp_min(0)
    return dict(input_ids=x,attention_mask=mask,position_ids=pos)


@torch.inference_mode()
def evaluate(reader,prompts,pilot=False):
    t=time.monotonic()
    seqs=reader.tokenizer([START+x+END for x in prompts],add_special_tokens=False)["input_ids"]
    if pilot:
        assert all(reader.tokenizer.decode(tokens)==START+text+END for text,tokens in zip(prompts,seqs,strict=True))
    a,b=(reader.single(x) for x in ("A","B"))
    pad=reader.tokenizer.pad_token_id
    assert pad is not None
    logs=[None]*len(prompts)
    cost=Counter()
    for batch in batches(seqs):
        args=padded([seqs[i] for i in batch],pad)
        z=reader.net(**args,use_cache=False,logits_to_keep=1).logits[:,-1].float()
        assert torch.isfinite(z).all()
        if pilot:
            for j in set((0,len(batch)-1)):
                assert args["input_ids"][j][args["attention_mask"][j].bool()].tolist()==seqs[batch[j]]
            # Validate the final position and model input path with the identical mask.
            embed=reader.embed(args["input_ids"])
            direct=reader.net(inputs_embeds=embed,attention_mask=args["attention_mask"],
                position_ids=args["position_ids"],use_cache=False,logits_to_keep=1).logits[:,-1]
            torch.testing.assert_close(z,direct.float(),rtol=0,atol=0)
        best=z.topk(2,dim=1)
        for i,ids,values in zip(batch,best.indices.tolist(),best.values.tolist(),strict=True):
            answer=reader.tokenizer.decode([ids[0]]) if values[0]>values[1] else ""
            logs[i]=dict(sha=fingerprint(prompts[i]),width=len(seqs[i]),answer=answer,
                         ids=ids,logits=values,a=a,b=b)
        cost.update(calls=len(batch),padded=args["input_ids"].numel(),
                    input=sum(len(seqs[i]) for i in batch),batches=1)
        if cost["batches"]%50==0:
            print("reader",cost["calls"],"of",len(prompts),round(time.monotonic()-t,1),"s",flush=True)
    return logs,dict(cost,seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated(),
                     longest=max(map(len,seqs)))
