"""Task 00374. Compare consecutive passing tests and one isolated success."""
import argparse
from pathlib import Path

import numpy as np

from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
import peak_media as P
from smooth_media import PALETTE
from synapse_media import save
from veto_media import title


def intervals(requests,armed,rows):
    """Track the bit from the first pass until confirmation, interruption or failure."""
    waiting = None
    spans = []
    if len(requests)!=len(armed):
        raise ValueError("Missing request or state")
    for t,(asked,flag) in enumerate(zip(requests,armed,strict=True),1):
        if not asked and waiting:
            spans.append((waiting,t,"Interrupted"))
            waiting = None
        if t in rows:
            q = rows[t]
            if not asked or (waiting and t!=waiting+32):
                raise ValueError("Not the next request block")
            release = q.reason=="Standard" or (waiting is not None and q.passed)
            if release!=q.ok:
                raise ValueError("Incorrect allocation")
            if waiting:
                spans.append((waiting,t,"Release" if release else "Failed"))
                waiting = None
            elif q.passed and not release:
                waiting = t
        if bool(flag)!=(waiting is not None):
            raise ValueError("Armed flag disagrees with the decision")
    if waiting:
        spans.append((waiting,None,"Pending"))
    return spans


def read(out,scramble,smooth,peak):
    d = P.contrasts(out,scramble,smooth,peak,359)
    for r in d.runs:
        r.spans = intervals(r.data["requests"],r.data["armed"],r.rows)
    return d


def summary(d):
    p = Page()
    text = p.text
    title(p,d,"SECOND CHECK","Routing only    ·    4,096 ticks each","What changes when one successful block is insufficient?")
    text(28,104,"Ordered plays the original court. Random shuffles frames. Chunks shuffles groups of eight sequential frames.",14,NOTE)
    xs = (189,313,436,544,657,777,899)
    for x,h in zip(xs,("Old release","New release","Tests","First pass","Released","Failed","Pending"),strict=True):
        text(x,154,h,14,NOTE,True,"mm")
    for i,r in enumerate(d.runs):
        y = 193+34*i
        if i%2:
            p.box(20,y-16,940,y+16,PALE)
        done = sum(status=="Release" for _,_,status in r.spans)
        left = sum(stop is None for _,stop,_ in r.spans)
        vals = (r.old,r.when,len(r.rows),len(r.spans),done,len(r.spans)-done-left,left)
        text(28,y,r.name,15,PALETTE[i],True)
        for x,v in zip(xs,vals,strict=True):
            text(x,y,f"{v:,}" if v is not None else "None",15,INK,x==313,"mm")
    text(28,302,"A first pass stores one bit. Failure or interruption clears it. Only an immediate second pass confirms it.",14,NOTE)
    text(28,337,"The original strict agreement test can release on its own. Each test uses 32 consecutive high-error requests.",14,NOTE)
    text(28,388,"Choices and proposed writes compared with the single-block rule in vm-00358",16,INK,True)
    xs = (247,449,645,850)
    for x,h in zip(xs,("Assigned","Proposals","Changed choices","Changed writes"),strict=True):
        text(x,428,h,14,NOTE,True,"mm")
    for i,r in enumerate(d.runs):
        y = 462+32*i
        text(28,y,r.name,15,PALETTE[i],True)
        for x,v in zip(xs,((r.data["chosen"]<255).sum(),(r.writes<3).sum(),*r.changed),strict=True):
            text(x,y,f"{v:,}",15,INK,True,"mm")
    text(28,569,"Counts include the switch out of E. The router proposed writes without training or measuring forecast accuracy.",14,NOTE)
    return p


def paired(d):
    p = Page()
    text = p.text
    title(p,d,"CONSECUTIVE TESTS","First pass and next block","Why does the second block separate the two recordings?")
    text(28,106,"Every first pass in this run and its follow-up. Each exception needs geometric separation and smooth motion.",14,NOTE)
    xs = (221,361,480,603,732,868)
    for x,h in zip(xs,("Request ticks","Agreement","Cosine","2 × peak","8-tick mean","Result"),strict=True):
        text(x,150,h,14,NOTE,True,"mm")
    row = 0
    for j,r in enumerate(d.runs):
        for first,stop,status in r.spans:
            for t in (first,stop):
                q = r.rows[t]
                y = 188+37*row
                if j:
                    p.box(20,y-17,940,y+17,PALE)
                text(28,y,r.name,15,PALETTE[j],True)
                vals = (f"{t-31:,}–{t:,}",f"{q.agreement:.4f}",f"{q.cosine:.4f}",f"{2*q.near:.4f}",
                        f"{q.far:.4f}","Wait" if t==first else status)
                for x,v in zip(xs,vals,strict=True):
                    color = (GOOD if q.ok else BAD if not q.passed else INK) if x==868 else INK
                    text(x,y,v,15,color,x==868,"mm")
                row += 1
    text(28,358,"A smooth block needs twice its largest one-tick change to stay below its mean eight-tick change.",15,INK,True)
    for i,r in enumerate((d.runs[0],d.runs[2])):
        y = 406+53*i
        first,stop,status = r.spans[0]
        text(28,y,r.name,15,PALETTE[2*i],True)
        for j,t in enumerate((first,stop)):
            q = r.rows[t]
            for k,v in enumerate(q.jumps[8:]):
                x = 140+j*359+14*k
                p.box(x,y+17-13*v,x+10,y+17,BAD if 2*v>=q.far else GOOD)
        text(933,y,status,14,INK,True,"rm")
    text(28,513,"Bars show 24 one-tick changes per block. An orange bar alone is large enough to fail the motion check.",14,NOTE)
    text(28,560,"The requests in a pair are disjoint. Their underlying frame histories overlap. The same recordings informed the rule.",14,NOTE)
    return p


def scenes(d):
    for r in (d.runs[0],d.runs[2]):
        first,stop,_ = r.spans[0]
        for t in range(first-14,stop+7):
            yield P.event(d,t),3*FPS if t in (first,stop) else 2
    yield paired(d),11*FPS
    yield summary(d),10*FPS


def render(out,scramble,smooth,peak):
    d = read(out,scramble,smooth,peak)
    save(out,(summary(d),paired(d)),scenes(d))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out","scramble","smooth","peak"):
        p.add_argument("--"+name,type=Path,required=True)
    render(**vars(p.parse_args()))
