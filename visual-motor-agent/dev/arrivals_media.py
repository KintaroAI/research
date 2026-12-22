"""Task 00376. Compare fast admission with refusal on eight paired court sections."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from arrivals_inputs import PAIRS, STRIDE, WIDTH
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from isolate_media import isolate
from smooth_media import distances
from suffix_media import panel
from synapse_media import save
from twice_media import intervals
from veto_media import title

ARMS = ("Strict","Relaxed")
HUES = ("#31538a","#754797")


def section(movie,i):
    start = STRIDE*i
    frames = movie[start:start+31+WIDTH]
    if len(frames)!=31+WIDTH:
        raise ValueError("Incomplete recording")
    return frames


def trial(path,frames,factor):
    with np.load(path) as f:
        data = dict(f)
    checks = {}
    for j in np.flatnonzero(data["agreement"]!=-1):
        t = int(j)+1
        near,far = distances(frames,t)
        peak,mean = near.max(),far.mean()
        np.testing.assert_allclose([peak,mean],[data["near"][j],data["far"][j]],rtol=0,atol=1e-12)
        a,b,c = (data[k][j] for k in ("agreement","required","cosine"))
        standard = a>=b
        passed = standard or (isolate(a,c) and factor*peak<mean)
        checks[t] = SimpleNamespace(t=t,near=peak,far=mean,passed=passed,ok=bool(data["cede"][j]),
                                    reason="Standard" if standard else "Exception")
    spans = intervals(data["requests"],data["armed"],checks)
    releases = np.flatnonzero(data["cede"])
    when = int(releases[0])+1 if len(releases) else None
    if len(releases)>1 or (when and max(checks)!=when):
        raise ValueError("Unexpected release history")
    return SimpleNamespace(when=when,rows=checks,spans=spans,armed=data["armed"])


def timely(tick,limit):
    """The final request covers a 32-frame window. The block covers 63 frames."""
    return tick is not None and 63<=tick<=limit


def totals(pairs):
    return (sum(timely(a,100) for a,b in pairs),sum(timely(a,500) for a,b in pairs),
            sum(a is None for a,b in pairs),sum(b is not None for a,b in pairs),
            sum(timely(a,500) and b is None for a,b in pairs))


def read(out):
    movie = np.load(out/"frames.npy",mmap_mode="r")
    with np.load(out/"stream.npz") as f:
        order = f["order"]
    if order.shape!=(2*PAIRS,WIDTH):
        raise ValueError("Expected eight paired arrivals")
    frames = [section(movie,i) for i in range(len(order))]
    for i in range(0,len(order),2):
        np.testing.assert_array_equal(np.diff(order[i]),np.ones(WIDTH-1))
        np.testing.assert_array_equal(np.sort(order[i+1]),order[i])
        np.testing.assert_array_equal(frames[i+1][31:],frames[i][31+order[i+1]-order[i,0]])
    runs = [[trial(out/name/f"{i}.npz",f,2-j) for i,f in enumerate(frames)] for j,name in enumerate(ARMS)]
    pairs = [[(a.when,b.when) for a,b in zip(row[::2],row[1::2],strict=True)] for row in runs]
    return SimpleNamespace(number=361,order=order,frames=frames,runs=runs,pairs=pairs)


def table(d):
    p = Page()
    text = p.text
    title(p,d,"PAIRED ARRIVALS","One court recording    ·    no training","How quickly does each recording get a slot?")
    text(28,108,"Each row uses the same 4,096 frames per rule. The Groups column uses shuffled eight-frame sequences.",14,NOTE)
    for i,name in enumerate(ARMS):
        text(375+383*i,151,name+"    ·    release tick",16,HUES[i],True,"mm")
        for k,h in enumerate(("Ordered","Groups","Pass")):
            text(245+130*k+383*i,185,h,14,NOTE,True,"mm")
    text(28,185,"Section",14,NOTE,True)
    for k in range(PAIRS):
        y = 224+35*k
        if k%2:
            p.box(20,y-16,940,y+16,PALE)
        text(28,y,str(k+1),15,INK,True)
        for i,pairs in enumerate(d.pairs):
            a,b = pairs[k]
            x = 245+383*i
            text(x,y,f"{a:,}" if a else "—",15,GOOD if timely(a,500) else BAD,True,"mm")
            text(x+130,y,f"{b:,}" if b else "—",15,BAD if b else NOTE,True,"mm")
            text(x+260,y,"Yes" if timely(a,500) and not b else "No",15,INK,True,"mm")
    text(28,514,"A dash means no release through tick 4,096. A pair needs a pure ordered release by 500 and no shuffled release.",14,NOTE)
    text(28,556,"Sections do not overlap. Every path starts with the same memory and 31 preceding letter images.",14,NOTE)
    return p


def summary(d):
    p = Page()
    text = p.text
    title(p,d,"MOTION RULE","Eight sections per condition","What does relaxing the motion check change?")
    text(28,110,"Each exception needs two consecutive qualifying blocks. The original agreement rule can still release on its own.",14,NOTE)
    text(28,153,"Strict     ·     2 × peak < mean at eight ticks",16,HUES[0],True)
    text(501,153,"Relaxed     ·     peak < mean at eight ticks",16,HUES[1],True)
    text(28,192,"Peak is the largest one-tick pixel change among 24 images. Both rules use the same geometric separation test.",14,NOTE)
    xs = (230,366,532,704,878)
    for x,h in zip(xs,("By 100","By 500","No release","False release","Pairs passed"),strict=True):
        text(x,254,h,14,NOTE,True,"mm")
    for i,name in enumerate(ARMS):
        y = 293+i*42
        text(28,y,name,16,HUES[i],True)
        for x,v in zip(xs,totals(d.pairs[i]),strict=True):
            text(x,y,f"{v} / 8",16,INK,True,"mm")
    text(28,382,"First three columns cover ordered arrivals. A false release means the shuffled groups received a slot.",14,NOTE)
    text(28,427,"Completed 32-request blocks across all eight sections",16,INK,True)
    for i,row in enumerate(d.runs):
        text(28,469+35*i,ARMS[i],15,HUES[i],True)
        for j,label in enumerate(("Ordered","Groups")):
            count = sum(len(r.rows) for r in row[j::2])
            text(229+j*325,469+35*i,f"{label}    {count:,}",15,INK,True)
    text(28,561,"Tests end at release. Consecutive request blocks share underlying frames. No accuracy tests were performed.",14,NOTE)
    return p


def play(d,i,t,caption):
    p = Page()
    text = p.text
    title(p,d,"RECORDINGS",f"Section {i+1}    ·    tick {t:,}",caption)
    text(28,107,"The numbers identify source frames. Gray squares mean no release yet. A colored square marks a released slot.",14,NOTE)
    for j,label in enumerate(("Ordered","Groups")):
        k = 2*i+j
        x = 244+472*j
        text(x,148,label,17,INK,True,"mm")
        for v in range(3):
            u = x+141*(v-1)
            h = t-3+v
            panel(p,u,182,123,d.frames[k][31+h])
            text(u,331,f"{d.order[k,h]+1:,}",14,NOTE,True,"mm")
        for a,runs in enumerate(d.runs):
            r = runs[k]
            y = 390+80*a
            open_now = r.when and r.when<=t
            status = f"Released at {r.when:,}" if open_now else "One pass" if r.armed[t-1] else "Waiting"
            p.box(x-200,y-12,x-176,y+12,HUES[a] if open_now else PALE)
            text(x-159,y,ARMS[a],16,HUES[a],True)
            text(x+199,y,status,16,INK,True,"rm")
            q = next((q for u,q in reversed(r.rows.items()) if u<=t),None)
            if q:
                text(x,y+30,f"Test {q.t:,}    ·    peak {q.near:.3f}    ·    8-tick mean {q.far:.3f}",14,NOTE,False,"mm")
    text(28,558,"Strict compares twice the peak with the eight-tick mean. Relaxed compares the peak directly.",14,NOTE)
    return p


def scenes(d):
    cases = [(0,32,145,"First section    ·    same images, different order")]
    later = d.pairs[0][0][0]
    if later and later>145:
        cases.append((0,max(146,later-40),min(WIDTH,later+5),"First section    ·    waiting for Strict"))
    false = [(t,i) for i,(_,t) in enumerate(d.pairs[1]) if t is not None]
    if false:
        t,i = min(false)
        cases.append((i,max(3,t-43),min(WIDTH,t+5),"Earliest shuffled release under Relaxed"))
    for i,start,stop,caption in cases:
        holds = {r.when for row in d.runs for r in row[2*i:2*i+2]}
        for t in range(start,stop+1):
            yield play(d,i,t,caption),2*FPS if t in holds else 2
    yield table(d),11*FPS
    yield summary(d),10*FPS


def render(out):
    d = read(out)
    save(out,(table(d),summary(d)),scenes(d))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    render(**vars(p.parse_args()))
