"""Select a memory by asking how well it predicts the observed return, before the question."""
from __future__ import annotations
from collections import Counter
import time

import torch
import torch.nn.functional as F

from reading_gpu import padded,batches
from reading_notes import encode


@torch.inference_mode()
def score(reader,examples,pilot=False):
    """Each example contains past IDs, observed return IDs. No future token is supplied."""
    separator=encode(reader,"\n\n")
    seqs=[context+separator+suffix[:-1] for context,suffix in examples]
    assert all(suffix for context,suffix in examples)
    t=time.monotonic()
    values=[None]*len(examples)
    cost=Counter()
    for step,ix in enumerate(batches(seqs,limit=4608,maximum=24),1):
        args=padded([seqs[i] for i in ix],reader.tokenizer.pad_token_id)
        n=max(len(examples[i][1]) for i in ix)
        # Last n next-token predictions, right aligned. The target suffix itself
        # is never visible at the position that predicts it.
        z=reader.net(**args,logits_to_keep=n,use_cache=False).logits
        assert torch.isfinite(z).all()
        gold=torch.tensor([[-100]*(n-len(examples[i][1]))+examples[i][1] for i in ix],device=z.device)
        # Flatten positions to keep the 151,936-way vocabulary contiguous for
        # the reduction. Validate against a separate FP64 calculation below.
        loss=F.cross_entropy(z.float().reshape(-1,z.shape[-1]),gold.flatten(),
                             reduction="none",ignore_index=-100).reshape_as(gold)
        if pilot:
            j=0
            count=len(examples[ix[j]][1])
            assert args["input_ids"][j,-count:].tolist()==[separator[-1]]+examples[ix[j]][1][:-1]
            single=z[j,-count:].double()
            manual=single.logsumexp(-1)-single.gather(1,gold[j,-count:,None]).flatten()
            if step==1:
                old=F.cross_entropy(z.float().transpose(1,2),gold,reduction="none",
                                    ignore_index=-100)[j,-count:]
                print("max error vs FP64 on first suffix before",float((old-manual).abs().max()),
                      "after",float((loss[j,-count:]-manual).abs().max()),flush=True)
            torch.testing.assert_close(manual,loss[j,-count:].double(),rtol=1e-5,atol=1e-5)
            del single,manual
        for i,row in zip(ix,loss.tolist(),strict=True):
            size=len(examples[i][1])
            assert not any(row[:-size])
            values[i]=row[-size:]
        cost.update(calls=len(ix),input=sum(len(seqs[i]) for i in ix),
                    padded=args["input_ids"].numel(),targets=sum(len(examples[i][1]) for i in ix))
        if step%100==0:
            print("likelihood",cost["calls"],"of",len(examples),round(time.monotonic()-t,1),"s",flush=True)
        del z,loss
    return values,dict(cost,seconds=time.monotonic()-t)
