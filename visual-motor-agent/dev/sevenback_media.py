"""Task 00379. Follow the shared visual writer and two optimizer policies."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import competition_inputs
import cross_data
import cross_discs
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
import fourth_eval
from fourth_media import rate
import nearby_inputs
from sevenback_inputs import ARMS, LENGTH, TICKS, WORLDS
import seventh_inputs
from suffix_media import panel
from synapse_media import save
from trace_train import original
from vectors_train import PRIVATE
from veto_eval import fingerprint
from veto_media import title

NAMES = ("Court","D","E","F","G","Base")
PALETTE = ("#336aac","#d79028","#96569d","#158978","#c34e42","#647487")
MAPPING = (5,0,1,2,3,4)
# A and Discs share the fixed reference. Use distinct colors for their observations.
WORLD_IDS = (6,7,1,2,0,3,4)
COLORS = (*PALETTE,"#6875cb","#389bb5",PALE)
MEASURES = ("joint","DF","DG","FG","D","E","G","Discs","paddle","DFG","poison","ball")
LABELS = ("A+D","D+F","D+G","F+G","D","E","G","Food","Paddle","D+F+G","Poison","Ball")
FLOORS = (60,60,60,60,80,80,80,45,70,None,None,None)
VISIT = dict(D="DG", G="DG", F="DF", E="E", Breakout="paddle")
MODES = ("","permanent_")


def measure(q,key):
    return rate(q,key) if key in ("ball","paddle") else q["pct"][key]


def timeline(order,lengths):
    ends = np.cumsum(lengths)
    return [SimpleNamespace(index=i,world=WORLDS[j],start=int(t-n),end=int(t),length=int(n))
            for i,(j,n,t) in enumerate(zip(order,lengths,ends,strict=True))]


def open_cases():
    """Match sample zero for motion and the first age-three board for letters."""
    sources = dict(A=cross_data.exam("A"), D=cross_data.exam("D"), E=competition_inputs.exam(),
                   F=nearby_inputs.exam(), G=seventh_inputs.exam())
    cases = {}
    for w,b in sources.items():
        frames = cross_data.render(np.stack((b["history"][3,0,-1],b["future"][3,0,6])))
        cases[w] = SimpleNamespace(row=384,index=1,horizon=7,frames=frames)
    for w,source in (("Breakout",fourth_eval),("Discs",cross_discs)):
        x,y = source.cases()
        cases[w] = SimpleNamespace(row=0,index=0,horizon=8,frames=(x[0,-1],y[0,7]))
    return cases


def prediction(out,folder,v,example,slot,base):
    with np.load(folder/f"{v.end}.npz") as f:
        values = base[f["indices"]] if slot==5 else f["values"][slot]
    with np.load(out/"forecasts"/f"{v.world}_{fingerprint(values)}.npz") as f:
        image = f["sample"][example.index,example.horizon-1]
    return slot,image


def arm(out,name,d,base):
    folder = out/name
    with np.load(folder/"selection.npz") as f:
        np.testing.assert_array_equal(f["ticks"],TICKS)
        raw,writes = f["chosen"],f["writes"]
        routes = {w:f[w+"_route"] for w in WORLDS}
    with np.load(folder/"training.npz") as f:
        np.testing.assert_array_equal(writes,f["chosen"])
    with np.load(folder/"events.npz") as f:
        residents,cold,evicted = f["residents"],f["cold"],f["evicted"]
    if residents.shape!=(LENGTH,5) or not np.isin(raw,[0,1,2,3,4,5,255]).all():
        raise ValueError("Unexpected number of keys or optimizer slots")
    # Use 8 for empty space on the timelines, keeping 5 for the fixed reference.
    key = np.full(LENGTH,8,np.uint8)
    key[raw!=255] = np.take(MAPPING,raw[raw!=255])
    rows,samples = {},[]
    for i,t in enumerate(TICKS):
        for mode in MODES:
            q = json.loads((folder/f"{mode}score_{t}.json").read_text())["Key"]
            for w in WORLDS:
                np.testing.assert_array_equal(np.bincount(routes[w][i],minlength=6),q["choice"][w])
            rows[t,mode] = q
    for v in d.visits:
        c = d.examples[v.world]
        slot = int(routes[v.world][TICKS.index(v.end),c.row])
        samples.append(prediction(out,folder,v,c,slot,base))
    return SimpleNamespace(key=key,writes=writes,residents=residents,cold=cold,evicted=evicted,
                           quarter=np.load(folder/"cold_rate.npy"),rows=rows,samples=samples)


def read(out,vision,discs):
    info = json.loads((vision/"vision.json").read_text())
    if (info["model"]["size"],info["cell"])!=(64,16):
        raise ValueError("Unexpected board dimensions")
    with np.load(out/"stream.npz") as f:
        order,lengths,labels = f["order"],f["lengths"],f["labels"]
        np.testing.assert_array_equal(labels,np.repeat(order,lengths))
    state,_ = original(discs,960000)
    d = SimpleNamespace(number=364,visits=timeline(order,lengths),labels=labels,
                        frames=np.load(out/"frames.npy",mmap_mode="r")[31:31+LENGTH],
                        examples=open_cases())
    d.runs = [arm(out,name,d,state["weights"].numpy()) for name in ARMS]
    a,b = d.runs
    np.testing.assert_array_equal(a.key,b.key)
    np.testing.assert_array_equal(a.writes,b.writes)
    d.strips = (np.take(WORLD_IDS,labels),a.key,np.where(a.writes==5,8,a.writes),a.residents[:,0])
    return d


def strip(p,x,y,width,height,ids):
    """Run-length display. Every tick occupies equal time, including brief gaps."""
    edges = np.r_[0,1+np.flatnonzero(ids[1:]!=ids[:-1]),len(ids)]
    for a,b in zip(edges[:-1],edges[1:]):
        p.box(x+a*width/len(ids),y,x+b*width/len(ids),y+height,COLORS[ids[a]])


def bands(p,d,y,begin,end,cursor=None):
    for i,(label,values) in enumerate(zip(("Observed","Key","Writer","One saved"),d.strips,strict=True)):
        p.text(28,y+i*28+10,label,14,NOTE,True)
        strip(p,150,y+i*28,780,20,values[begin:end])
    if cursor is not None:
        x = 150+780*(cursor-begin-.5)/(end-begin)
        p.box(x-2,y-4,x+2,y+108,"white")
        p.box(x-1,y-4,x+1,y+108,INK)
    for j in range(5):
        p.text(150+j*195,y+123,f"{begin+max(1,round((end-begin)*j/4)):,}",13,NOTE,anchor="mm")


def persistent(histories):
    """Private vectors, Adam moments, six visual keys and two guard sums."""
    return 4*((5+2*histories)*PRIVATE+8*4096)


def overview(d):
    p = Page()
    title(p,d,"SEVEN WORLDS","84 visits    ·    48,000 ticks","How often does the optimizer have to start over?")
    p.text(28,106,"Same frames and writer choices. One saves only the last confirmed writer’s optimizer history.",15,NOTE)
    for i,(name,color) in enumerate(zip((*NAMES,"A","Discs"),COLORS[:-1],strict=True)):
        x = 28+i*114
        p.box(x,135,x+18,153,color)
        p.text(x+26,145,name,15,INK,True)
    bands(p,d,177,0,LENGTH)
    p.text(28,330,"Court is Breakout. A and Discs use Base. Pale gaps mean no key or no update. Thin events may be subpixel.",14,NOTE)
    for x,label in zip((29,173,298,440,572,704,856),
                       ("Policy","Histories","Cold starts","Evictions","¼ rate writes","All writes","Final bytes")):
        p.text(x,385,label,15,NOTE,True,"lm" if x==29 else "mm")
    for j,(name,r) in enumerate(zip(ARMS,d.runs,strict=True)):
        y = 421+50*j
        p.box(26,y-21,932,y+21,PALE)
        p.text(34,y,name,20,INK,True)
        n = int((r.residents[-1]!=5).sum())
        data = (n,r.cold.sum(),(r.evicted!=5).sum(),r.quarter.sum(),(r.writes!=5).sum(),persistent(n))
        for x,value in zip((173,298,440,572,704,856),data,strict=True):
            p.text(x,y,f"{value:,}",19,INK,True,"mm")
    p.text(28,533,"Bytes count private weights, saved moments, keys and guard sums. Cold starts reset moments and use ¼ rate.",14,NOTE)
    p.text(28,568,"Eviction removes optimizer state. The specialist’s confirmed prediction weights remain available.",15,INK,True)
    return p


def slots(p,d,t,y):
    a,b = d.runs
    i = t-1
    sets = ([a.key[i]],[a.writes[i]],a.residents[i],b.residents[i])
    for j,label in enumerate(("Visual key","Updating","One saves","Keep saves")):
        p.text(285,y+39*j,label,16,NOTE,True)
    for x,s in enumerate((5,0,1,2,3,4)):
        u = 445+75*x
        p.text(u,y-32,NAMES[s],15,NOTE,True,"mm")
        for j,values in enumerate(sets):
            v = y+j*39
            on = s in values and (s!=5 or j==0)
            p.box(u-13,v-13,u+13,v+13,PALETTE[s] if on else PALE)
    for j,r in enumerate((a,b)):
        label = "Idle" if r.writes[i]==5 else ("¼ rate" if r.quarter[i] else "Full rate")
        p.text(929,y+78+39*j,label,14,NOTE,True,"rm")


def g_progress(writes,start,t):
    """Follow the first uninterrupted G run, including an outgoing mixed tail."""
    segment = writes[start:t]==4
    if not segment.any():
        return 0,None,False
    first = int(segment.argmax())
    run = segment[first:]
    n = len(run) if run.all() else int((~run).argmax())
    return n,(start+first+64 if n>=64 else None),n<len(run)


def switch(d,v,t,begin,end):
    p = Page()
    title(p,d,"FIRST TWO G RETURNS",f"Visit {v.index+1}    ·    tick {t:,}",
          f"Breakout to G    /    {v.length} ticks in G")
    p.text(28,106,"Each lit square shows the state after this tick. The first 32 updates are saved after 64 in a row.",14,NOTE)
    panel(p,137,135,184,d.frames[t-1])
    p.text(137,346,WORLDS[d.labels[t-1]],18,INK,True,"mm")
    slots(p,d,t,176)
    writer = d.runs[0].writes
    n,confirmed,ended = g_progress(writer,v.start,t)
    if t<=v.start:
        message = "Breakout is still on screen."
    elif not n:
        message = "G is on screen. Its writer has yet to start."
    elif n<64:
        message = f"{n} updates for G    ·    "+("run ended without confirmation" if ended else "still provisional")
    else:
        message = f"{n} updates for G    ·    first block saved at tick {confirmed:,}"
    p.text(285,345,message,17,INK,True)
    bands(p,d,385,begin,end,t)
    p.text(28,559,"The 32-frame window straddles a switch. The outgoing writer can continue after the display changes.",15,NOTE)
    return p


def sample(d,v):
    p = Page()
    x = (110,322,493,664,835)
    title(p,d,"VISIT ENDS",f"Visit {v.index+1} of 84    ·    tick {v.end:,}",
          f"{v.world}    /    {v.length:,} ticks")
    c = d.examples[v.world]
    h = c.horizon
    p.text(28,108,"Training stream",16,INK,True)
    p.text(241,108,"Open test case    /    "+("first board, age 3" if h==7 else "first history"),16,INK,True)
    p.box(207,101,208,340,PALE)
    panel(p,x[0],142,152,d.frames[v.end-1])
    panel(p,x[1],142,152,c.frames[0])
    panel(p,x[4],142,152,c.frames[1])
    for u,r in zip(x[2:4],d.runs,strict=True):
        slot,img = r.samples[v.index]
        panel(p,u,142,152,img)
        p.text(u,339,"via "+NAMES[slot],14,NOTE,anchor="mm")
    for u,s in zip(x,("Last frame","Last input",f"One +{h}",f"Keep +{h}",f"Answer +{h}"),strict=True):
        p.text(u,317,s,15,INK,True,"mm")
    key = "joint" if v.world=="A" else VISIT.get(v.world,v.world)
    label = LABELS[MEASURES.index(key)] if key in MEASURES else key
    a,b = (measure(r.rows[v.end,""],key) for r in d.runs)
    p.box(28,364,932,414,PALE)
    p.text(45,389,label+"    /    full open set",17,INK,True)
    p.text(493,389,f"One   {a:.2f}%",17,INK,True,"mm")
    p.text(760,389,f"Keep   {b:.2f}%",17,INK,True,"mm")
    p.text(28,451,"Saved optimizer histories",15,INK,True)
    for i,(name,r) in enumerate(zip(ARMS,d.runs,strict=True)):
        p.text(316,450+34*i,name,15,NOTE,True)
        for j,s in enumerate(NAMES[:5]):
            u = 380+114*j
            p.box(u,440+34*i,u+19,459+34*i,PALETTE[j] if j in r.residents[v.end-1] else PALE)
            p.text(u+26,450+34*i,s,14,NOTE)
    for k,r in enumerate(d.visits):
        x0 = 28+k*904/len(d.visits)
        p.box(x0,523,x0+9,544,COLORS[WORLD_IDS[d.labels[r.start]]])
        if k==v.index:
            p.box(x0,513,x0+9,519,INK)
    p.text(28,572,"Each block is one visit, regardless of length. Forecasts use live weights at its end.",15,NOTE)
    return p


def means(r,visits,key,mode,midpoint):
    """Average visits equally. The 384 reading excludes visits ending exactly there."""
    times = [v.start+384 if midpoint else v.end for v in visits if not midpoint or v.length>384]
    return float(np.mean([measure(r.rows[t,mode],key) for t in times])),len(times)


def visits_page(d):
    p = Page()
    title(p,d,"VISIT COMPARISON","Five adjustable specialists","What changes when the optimizer history is lost?")
    p.text(28,106,"Mean open accuracy in %. Each gap is One minus Keep, in percentage points. Each visit counts once.",15,NOTE)
    for x,name in ((418,"384 ticks in    ·    5 longer visits"),(770,"At departure    ·    all 12 visits")):
        p.text(x,145,name,15,INK,True,"mm")
    for x,h in zip((28,149,308,418,528,660,770,880),
                   ("Visit","Score","One","Keep","Gap","One","Keep","Gap"),strict=True):
        p.text(x,178,h,14,NOTE,True,"lm" if x<200 else "mm")
    for i,(w,key) in enumerate(VISIT.items()):
        visits = [v for v in d.visits if v.world==w]
        for j,mode in enumerate(MODES):
            y = 211+i*64+j*27
            if not i%2:
                p.box(26,y-13,933,y+13,PALE)
            p.text(30,y,w if j==0 else "Committed",15 if j==0 else 13,INK if j==0 else NOTE,j==0)
            if not j:
                p.text(149,y,LABELS[MEASURES.index(key)],15,NOTE,True)
            for x,midpoint in ((418,True),(770,False)):
                (a,n),(b,m) = [means(r,visits,key,mode,midpoint) for r in d.runs]
                if n!=m or n!=(5 if midpoint else 12):
                    raise ValueError("Missing return visits")
                p.text(x-110,y,f"{a:.2f}",15,INK,anchor="mm")
                p.text(x,y,f"{b:.2f}",15,INK,anchor="mm")
                p.text(x+110,y,f"{a-b:+.2f}",15,BAD if a-b<=-3 else INK,True,"mm")
    p.text(28,536,"The top line for each visit type uses live weights. The second uses only confirmed weights.",14,NOTE)
    p.text(28,570,"Orange flags a gap of −3 points or worse. Moment resets and reduced rates were tested together.",14,NOTE)
    return p


def retention(r,key):
    late = [t for t in TICKS if t>=24000]
    return tuple(min(measure(r.rows[t,mode],key) for t in late) for mode in MODES)


def results(d):
    p = Page()
    late = sum(t>=24000 for t in TICKS)
    title(p,d,"RETENTION",f"{len(TICKS)} readings    ·    {late} from 24k",
          "How low did each open score fall from 24k onward?")
    p.text(28,105,"Percentages. Each minimum covers all late readings, including 24k and 48k. The final column pair uses live weights.",14,NOTE)
    for x,s in ((316,"One minimum"),(562,"Keep minimum"),(811,"At tick 48,000")):
        p.text(x,144,s,16,INK,True,"mm")
    xs = (264,368,510,614,759,863)
    for x,s in zip((28,155,*xs),("Skill","Floor","Live","Saved","Live","Saved","One","Keep"),strict=True):
        p.text(x,175,s,14,NOTE,True,"lm" if x==28 else "mm")
    for i,(key,label,floor) in enumerate(zip(MEASURES,LABELS,FLOORS,strict=True)):
        y = 206+i*29
        if not i%2:
            p.box(26,y-14,932,y+14,PALE)
        p.text(29,y,label,15,INK,True)
        p.text(155,y,"—" if floor is None else str(floor),15,NOTE,anchor="mm")
        a,b = d.runs
        for x,v in zip(xs,(*retention(a,key),*retention(b,key),measure(a.rows[LENGTH,""],key),
                           measure(b.rows[LENGTH,""],key)),strict=True):
            p.text(x,y,f"{v:.2f}",15,BAD if floor and v<floor else INK,True,"mm")
    p.text(28,560,"Saved means committed weights. Pairs and the triple require correct answers on the same contested cells.",14,NOTE)
    p.text(28,584,"Orange marks missed floors. Triple, poison and ball are diagnostics. One seed on seven already familiar worlds.",14,NOTE)
    return p


def scenes(d,pages):
    yield pages[0],5*FPS
    for v in [v for v in d.visits if v.world=="G"][:2]:
        begin,end = v.start-12,min(v.start+142,v.end+19)
        _,confirmed,_ = g_progress(d.runs[0].writes,v.start,end)
        times = set(range(begin+1,end,2)) | {end,confirmed or end}
        for t in sorted(times):
            yield switch(d,v,t,begin,end),2*FPS if t==end else FPS if t==confirmed else 1
    seen = set()
    for v in d.visits:
        yield sample(d,v),FPS if v.world not in seen else 3
        seen.add(v.world)
    yield pages[1],5*FPS
    yield pages[2],6*FPS


def render(out,vision,discs):
    d = read(out,vision,discs)
    pages = overview(d),visits_page(d),results(d)
    save(out,pages,scenes(d,pages))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","vision","discs"):
        parser.add_argument("--"+name,type=Path,required=True)
    render(**vars(parser.parse_args()))
