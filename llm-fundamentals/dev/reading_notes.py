"""Frozen English memory notes with their original source and exact token provenance."""
from __future__ import annotations

from hashlib import sha256
import re
import time

import torch
from transformers import GenerationConfig

from memory_reader import START,END
from reading_gpu import batches,padded

LIMIT=40
INSTRUCTION=("Write one short sentence about the main event so I can remember this passage later. "
             "Keep the characters' names exactly as written. Use at most 22 words. "
             "Return the sentence only, with no heading.")


def mask(text,names):
    if not names:
        return text
    pattern=r"\b(?:"+"|".join(re.escape(w) for w in sorted(names))+r")\b"
    return re.sub(pattern,"Alex",text,flags=re.IGNORECASE)


def prompt(text):
    return START+"Passage:\n"+text+"\n\n"+INSTRUCTION+END


def stamp(text):
    return sha256(text.encode()).hexdigest()


def ends(ids,n):
    if n<0:
        raise ValueError("negative length")
    n=min(n,len(ids))
    return ids[:(n+1)//2]+ids[len(ids)-n//2:]


def config(reader):
    model=reader.net.generation_config
    return GenerationConfig(max_new_tokens=LIMIT,do_sample=False,num_beams=1,
                            pad_token_id=reader.tokenizer.pad_token_id,
                            eos_token_id=model.eos_token_id,bos_token_id=model.bos_token_id,
                            use_cache=True,disable_compile=True)


@torch.inference_mode()
def generate(reader,texts,*,pilot=False,notify=None):
    """One independent context per text. Never condition on another item's note."""
    begin=time.monotonic()
    strings=[prompt(t) for t in texts]
    seqs=reader.tokenizer(strings,add_special_tokens=False)["input_ids"]
    if pilot:
        assert all(reader.tokenizer.decode(s)==x for s,x in zip(seqs,strings,strict=True))
    cfg=config(reader)
    stops=cfg.eos_token_id if isinstance(cfg.eos_token_id,list) else [cfg.eos_token_id]
    assert stops and None not in stops
    log=[None]*len(texts)
    inputs=padded_inputs=generated=steps=0
    for step,ix in enumerate(batches(seqs,limit=12288,maximum=64),1):
        args=padded([seqs[i] for i in ix],cfg.pad_token_id)
        # Generation derives live position IDs from the attention mask on every step.
        args.pop("position_ids")
        x=args["input_ids"]
        out=reader.net.generate(**args,generation_config=cfg)
        assert torch.equal(x,out[:,:x.shape[1]])
        if pilot:
            replay=reader.net.generate(**args,generation_config=cfg)
            assert torch.equal(out,replay)
        suffix=out[:,x.shape[1]:].tolist()
        padded_inputs+=x.numel()
        steps+=len(ix)*len(suffix[0])
        for i,seq in zip(ix,suffix,strict=True):
            n=next((j for j,t in enumerate(seq) if t in stops),len(seq))
            ended=n<len(seq)
            assert (ended and all(x==cfg.pad_token_id for x in seq[n+1:])) or (not ended and n==LIMIT)
            ids=seq[:n]
            value=reader.tokenizer.decode(ids)
            log[i]=dict(source=stamp(texts[i]),text=value,ids=ids,
                        width=len(seqs[i]),end=seq[n] if ended else None)
            inputs+=len(seqs[i])
            generated+=n+int(ended)
        if notify and step%25==0:
            notify(step,sum(x is not None for x in log),time.monotonic()-begin)
    return log,dict(calls=len(texts),input=inputs,padded_input=padded_inputs,
                    generated=generated,padded_output=steps,seconds=time.monotonic()-begin)


def encode(reader,text):
    return reader.tokenizer.encode(text,add_special_tokens=False)


def views(reader,text,note):
    """Return raw, note and an extract of nominally matching length."""
    body=encode(reader,text)
    excerpt=ends(body,len(note["ids"]))
    return {"source":body,"note":note["ids"],"extract":excerpt}


def records(reader,docs,names,pilot=False):
    """Write the base text and a version without identifying names, before any questions."""
    texts=[]
    refs={}
    def put(t):
        if t not in refs:
            refs[t]=len(texts)
            texts.append(t)
        return refs[t]
    index=[]
    for r in docs:
        original=r["body"]
        redacted=mask(original,names)
        if r.get("alt") is not None:
            assert mask(r["alt"],names)==redacted
        index.append(dict(stamp=r["stamp"],body=put(original),masked=put(redacted)))
    # Alternate spellings are evaluation controls. They are never available for selection.
    for record,d in zip(index,docs,strict=True):
        if d.get("alt") is not None:
            record["alt"]=put(d["alt"])
    print("writing",len(texts),"unique notes from",len(docs),"passages",flush=True)
    def progress(step,n,seconds):
        print(f"notes {n}/{len(texts)}, {step} batches, {seconds:.1f}s",flush=True)
    notes,cost=generate(reader,texts,pilot=pilot,notify=progress)
    return index,notes,cost
