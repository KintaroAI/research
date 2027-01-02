"""Append a later observation in the same chat, keeping the actual generated ID."""
import time
import torch

from memory_reader import START, END
from .audit import require
from .read_cases import queries, validate
from .read_path import BATCH, answer, score_batch
from .bridge_score import BASE, report

FOLLOW = "Which city did that person visit? Reply with just the city name."


def grid(split,owner):
    rows = list(queries(split,"city"))
    validate(rows,split,"city")
    require(len(rows)==len(owner)*4,"assignment coverage")
    for i,r in enumerate(rows):
        o = owner[i//4]
        require(all(o[k]==r[k] for k in ("event","panel","role","order","verb","address"))
                and r["suffix"]==rows[i^16]["suffix"],"correspondence")
        r["person"] = o["gold"]
        mapping = {v.split()[0]:v.split()[2][:-1] for v in r["suffix"].splitlines()[:2]}
        require(mapping[r["person"]]==r["gold"],"reference map")
        r.update(first={},emitted={},pred={},top={})
    return rows


def second_turn(r):
    visits = "\n".join(r["suffix"].splitlines()[:2])
    return "<|im_end|>\n"+START+visits+"\n"+FOLLOW+END


def source(arm):
    if arm in ("Opposite","Reverse"):
        return "Soft",4
    if arm=="TextOpposite":
        return "Text",4
    return arm,0


@torch.no_grad()
def replay_first(reader,owner,text,soft):
    """Regenerate all earlier choices, including ties, before appending a turn."""
    first = reader.embed(reader.tokens([START]).expand(len(owner),-1))
    end = reader.embed(reader.tokens([o["suffix"]+END for o in owner]))
    times = {}
    for arm,records in (("Text",text),("Empty",None),("Soft",soft)):
        if arm=="Soft" and soft is None:
            continue
        copies = [dict(address=o["address"]) for o in owner]
        times[arm] = answer(reader,copies,arm,first,end,records)
        require(all(r["pred"][arm]==o["pred"][arm] and r["top"][arm]==o["top"][arm]
                    for r,o in zip(copies,owner,strict=True)),(arm,"first replay"))
    return times


def emit(rows,owner,arm):
    first,mask = source(arm)
    for i,r in enumerate(rows):
        o = owner[(i//4)^mask]
        r["first"][arm] = o["pred"][first]
        r["emitted"][arm] = o["top"][first][0][0]


@torch.no_grad()
def follow(reader,owner,rows,arm,event,check_ids=False,copy_cue=None):
    """Only the selected event and generated token differ across nonempty arms."""
    emit(rows,owner,arm)
    start = time.perf_counter()
    head = reader.tokens([START])
    ask = reader.tokens([o["suffix"]+END for o in owner])
    turns = ([second_turn(r) for r in rows] if copy_cue is None
             else copy_cue(reader,rows,arm))
    later = reader.tokens(turns)
    generated = torch.tensor([[r["emitted"][arm]] for r in rows],device=head.device)
    verify = None
    if check_ids:
        require(arm=="Text","text only")
        words = reader.tokenizer.batch_decode(generated.cpu().tolist())
        prompts = [START+r["event"]+"\n"+owner[i//4]["suffix"]+END+words[i]+turns[i]
                   for i,r in enumerate(rows)]
        verify = reader.tokens(prompts)
    for j in range(0,len(rows),BATCH):
        s = slice(j,j+BATCH)
        group = rows[s]
        context = [reader.embed(head).expand(len(group),-1,-1)]
        if event is not None:
            positions = [r["address"]["Text"] for r in group]
            context.append(event[positions])
        suffix = ask[j//4:(j+len(group))//4].repeat_interleave(4,dim=0)
        prefix = torch.cat([*context,reader.embed(suffix)],1)
        inputs = torch.cat([prefix,reader.embed(generated[s]),reader.embed(later[s])],1)
        ref = verify[s] if check_ids else None
        if check_ids:
            require(torch.equal(reader.embed(ref),inputs),"chat boundary")
        for r,(result,details) in zip(group,score_batch(reader,inputs,ref),strict=True):
            r["pred"][arm] = result
            r["top"][arm] = details
    seconds = time.perf_counter()-start
    print(arm,"second",len(rows),inputs.shape[1],round(seconds,2),"s",flush=True)
    return dict(positions=inputs.shape[1],seconds=seconds)


def reverse(rows,owner):
    emit(rows,owner,"Reverse")
    for i,r in enumerate(rows):
        flipped = rows[i^16]
        require(flipped["address"]["Soft"]==r["address"]["Reverse"]
                and flipped["emitted"]["Soft"]==r["emitted"]["Reverse"]
                and second_turn(r)==second_turn(flipped)
                and owner[i//4]["suffix"]==owner[(i//4)^4]["suffix"],"permutation")
        r["pred"]["Reverse"] = flipped["pred"]["Soft"]
        r["top"]["Reverse"] = flipped["top"]["Soft"]


def evaluate(reader,owner,split,text,soft=None,copy_cue=None):
    rows = grid(split,owner)
    timing = dict(first=replay_first(reader,owner,text,soft))
    for arm in BASE:
        timing[arm] = follow(reader,owner,rows,arm,None if arm=="Empty" else text,
                             check_ids=split=="pilot" and arm=="Text",copy_cue=copy_cue)
    control = report(rows,timing)
    print("text controls",control["gates"],control["scores"],flush=True)
    if soft is None or not control["qualified"]:
        return control
    timing["Soft"] = follow(reader,owner,rows,"Soft",soft,copy_cue=copy_cue)
    timing["Opposite"] = follow(reader,owner,rows,"Opposite",soft,copy_cue=copy_cue)
    reverse(rows,owner)
    if copy_cue is not None:
        copy_cue(reader,rows,"Reverse")
        require(all(r["question"]["Reverse"]==rows[i^16]["question"]["Soft"]
                    and r["inserted"]["Reverse"]==rows[i^16]["inserted"]["Soft"]
                    for i,r in enumerate(rows)),"copied cue permutation")
    return report(rows,timing)
