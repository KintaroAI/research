"""Task 00380. Separate optimizer retention from step size on the paddle test."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from fourth_eval import recording
import sevenback_media as S
from suffix_media import panel
from synapse_media import save
from trace_train import original
from veto_eval import fingerprint
from veto_media import title

ARMS = ("One","Matched","Keep")
COLORS = ("#3e5f9c","#00765e","#b15718")
LIVE, SAVED = S.MODES


def check_pair(runs):
    one,matched,keep = runs
    for r in (matched,keep):
        np.testing.assert_array_equal(one.key,r.key)
        np.testing.assert_array_equal(one.writes,r.writes)
    np.testing.assert_array_equal(one.quarter,matched.quarter)
    for k in ("cold","evicted","residents"):
        np.testing.assert_array_equal(getattr(matched,k),getattr(keep,k))


def read(out,vision,discs,sevenback):
    info = json.loads((vision/"vision.json").read_text())
    if info["model"]["size"]!=64:
        raise ValueError("Expected 64-pixel images")
    with np.load(sevenback/"stream.npz") as f:
        visits = [v for v in S.timeline(f["order"],f["lengths"]) if v.world=="Breakout"]
        if len(visits)!=12 or sum(v.length>384 for v in visits)!=5:
            raise ValueError("Expected the twelve vm-00364 Breakout visits")
    state,_ = original(discs,960000)
    base = state["weights"].numpy()
    # The first open history from the first recording, independent of the visit.
    exam,episodes,starts = recording(1001)
    open_frames = exam.frames[episodes[0],starts[0]+np.arange(9)]
    d = SimpleNamespace(number=365,visits=visits,runs=[],probe=open_frames,
                        frames=np.load(sevenback/"frames.npy",mmap_mode="r")[31:31+S.LENGTH],
                        examples={"Breakout":SimpleNamespace(row=0,index=0,horizon=8)})
    for name in ARMS:
        folder = out if name=="Matched" else sevenback
        r = S.arm(folder,name,d,base)
        r.probes = []
        for v,(slot,final) in zip(visits,r.samples,strict=True):
            with np.load(folder/name/f"{v.end}.npz") as f:
                values = base[f["indices"]] if slot==5 else f["values"][slot]
            path = folder/"forecasts"/f"Breakout_{fingerprint(values)}.npz"
            with np.load(path) as f:
                movie = f["sample"][0]
            np.testing.assert_array_equal(final,movie[7])
            r.probes.append(movie)
        d.runs.append(r)
    check_pair(d.runs)
    return d


def paddle(r,t,mode=LIVE):
    return S.measure(r.rows[t,mode],"paddle")


def contrasts(values):
    one,matched,keep = values
    return matched-one,matched-keep


def averages(d,mode=LIVE,mid=False):
    return [S.means(r,d.visits,"paddle",mode,mid)[0] for r in d.runs]


def visit_rate(r,v):
    """Restrict the rate comparison to the court writer during this visit."""
    window = slice(v.start,v.end)
    active = r.writes[window]==0
    rates = r.quarter[window][active]
    if not len(rates):
        return "Idle"
    if np.all(rates):
        return "¼ rate"
    return "Mixed" if rates.any() else "Full rate"


def exits(d):
    p = Page()
    title(p,d,"BREAKOUT","One stream    ·    12 visits","How well does each policy retain the paddle?")
    p.text(28,106,"Mean live accuracy on the open test at each exit. Every visit counts once. Quarter rate means 0.000075 per step.",14,NOTE)
    for i,(r,name,color,avg) in enumerate(zip(d.runs,ARMS,COLORS,averages(d),strict=True)):
        x = 28+i*305
        p.box(x,135,x+292,216,PALE)
        p.box(x,135,x+5,216,color)
        p.text(x+18,159,name,21,color,True)
        p.text(x+279,159,f"{avg:.2f}%",22,INK,True,"rm")
        n = int((r.residents[-1]!=5).sum())
        p.text(x+18,195,f"{n} {'history' if n==1 else 'histories'}    ·    {r.quarter.sum():,} at ¼ rate",14,NOTE)
    # Horizontally offset coincident values to keep all three policy marks visible.
    xs = np.linspace(91,909,len(d.visits))
    def y(value):
        return 436-10*(value-65)
    for value in (65,70,75,80,85):
        color = BAD if value==70 else NOTE
        p.text(62,y(value),f"{value}%",13,color,True,"rm")
        p.box(74,y(value),928,y(value)+1,BAD if value==70 else "#d7e2eb")
    for j,x in enumerate(xs):
        p.text(x,458,str(j+1),14,NOTE,True,"mm")
    for i,(r,color) in enumerate(zip(d.runs,COLORS,strict=True)):
        pts = [(round(2*(x+8*(i-1))),round(2*y(paddle(r,v.end)))) for x,v in zip(xs,d.visits,strict=True)]
        p.draw.line(pts,fill=color,width=4)
        for x0,y0 in pts:
            p.draw.ellipse((x0-8,y0-8,x0+8,y0+8),fill=color,outline="white",width=2)
    p.text(28,492,"Breakout visit in time order. Red line marks the 70% floor. Quarter-rate counts above cover all seven worlds.",14,NOTE)
    a,b = contrasts(averages(d))
    p.text(28,533,f"Matched − One    {a:+.2f} points",18,INK,True)
    p.text(494,533,f"Matched − Keep    {b:+.2f} points",18,INK,True)
    p.text(28,568,"Same rates, more optimizer histories",15,NOTE)
    p.text(494,568,"Same histories retained, different rates",15,NOTE)
    return p


def table(d):
    p = Page()
    title(p,d,"VISIT DETAIL","Live open scores in %","Does a visit improve the paddle score?")
    p.text(28,106,"Entry and exit use live weights. Unconfirmed updates can be lost between visits, so the next entry may differ.",14,NOTE)
    for x,h in zip((46,122,204,285),("No.","Stream","Ticks","Exit at"),strict=True):
        p.text(x,148,h,14,NOTE,True,"mm")
    for x,name,color in zip((430,630,830),ARMS,COLORS,strict=True):
        p.text(x,140,name,17,color,True,"mm")
        p.text(x,161,"Entry   →   Exit    (change)",13,NOTE,anchor="mm")
    for i,v in enumerate(d.visits):
        y = 190+i*30
        if i%2==0:
            p.box(28,y-14,932,y+14,PALE)
        for x,n in zip((46,122,204,285),(i+1,v.index+1,v.length,v.end),strict=True):
            p.text(x,y,f"{n:,}",14,NOTE,True,"mm")
        for x,r in zip((430,630,830),d.runs,strict=True):
            a,b = paddle(r,v.start),paddle(r,v.end)
            p.text(x,y,f"{a:.2f}   →   {b:.2f}   ({b-a:+.2f})",14,BAD if b<70 else INK,False,"mm")
    p.text(28,552,"Stream gives the visit number across all 84 visits. Parentheses show the within-visit change in points.",14,NOTE)
    p.text(28,580,"Orange marks exits below 70%. Several readings may use the same saved predictor.",14,NOTE)
    return p


def misses(r,key,mode,start):
    threshold = S.FLOORS[S.MEASURES.index(key)]
    return sum(S.measure(r.rows[t,mode],key)<threshold for t in S.TICKS if t>=start)


def detail(d):
    p = Page()
    title(p,d,"READOUT CHECK","Paddle accuracy in %","What remains after updates are confirmed?")
    p.text(28,106,"The 384-tick comparison covers the five longer visits. The exit comparison includes all twelve.",15,NOTE)
    for x,h in zip((28,330,450,570,715,868),("Mean","One","Matched","Keep","M − One","M − Keep"),strict=True):
        p.text(x,145,h,15,NOTE,True,"lm" if x==28 else "mm")
    for i,(label,mid,mode) in enumerate((("384 ticks, live",True,LIVE),("384 ticks, saved",True,SAVED),
                                         ("Exit, live",False,LIVE),("Exit, saved",False,SAVED))):
        y = 178+i*31
        if i%2==0:
            p.box(27,y-14,933,y+14,PALE)
        p.text(30,y,label,15,INK,True)
        scores = averages(d,mode,mid)
        for x,v in zip((330,450,570),scores,strict=True):
            p.text(x,y,f"{v:.2f}",15,INK,anchor="mm")
        for x,v in zip((715,868),contrasts(scores),strict=True):
            p.text(x,y,f"{v:+.2f}",15,GOOD if abs(v)>=3 else INK,True,"mm")
    p.text(28,313,"M means Matched. Green marks a gap of at least 3 points in either direction.",14,NOTE)
    for x,h in zip((28,238,400,554,708,862),("Live / saved","Tick 30,775","Tick 43,895","Tick 48,000","Late minimum","Late misses"),strict=True):
        p.text(x,362,h,14,NOTE,True,"lm" if x==28 else "mm")
    for i,(name,color,r) in enumerate(zip(ARMS,COLORS,d.runs,strict=True)):
        y = 397+38*i
        p.text(28,y,name,16,color,True)
        pairs = [tuple(paddle(r,t,mode) for mode in S.MODES) for t in (30775,43895,48000)]
        for x,(a,b) in zip((238,400,554,708),(*pairs,S.retention(r,"paddle")),strict=True):
            p.text(x,y,f"{a:.2f} / {b:.2f}",14,BAD if min(a,b)<70 else INK,True,"mm")
        a,b = [misses(r,"paddle",mode,24000) for mode in S.MODES]
        p.text(862,y,f"{a} / {b}",15,BAD if a+b else INK,True,"mm")
    n = sum(t>=24000 for t in S.TICKS)
    p.text(28,528,f"Late misses count readings below 70% among {n} checks per readout from 24k. Orange marks a miss.",14,NOTE)
    p.text(28,566,"One matched schedule on familiar worlds. These comparisons do not test every combination of rate and history.",14,NOTE)
    return p


def preview(d,index,step):
    """Animate a fixed open forecast from each exit, separate from the training image."""
    p = Page()
    v = d.visits[index]
    title(p,d,"BREAKOUT VISITS",f"Stream visit {v.index+1}    ·    exit at {v.end:,}",
          f"Breakout {index+1} of 12    /    {v.length:,} ticks")
    p.text(28,106,"First open history, using live weights at exit. The test scores the paddle at +8 over all 1,024 histories.",15,NOTE)
    xs = (108,294,480,666,852)
    for x,label,color in zip(xs,("Last input",*ARMS,f"Answer +{step}"),(NOTE,*COLORS,NOTE),strict=True):
        p.text(x,142,label,16,color,True,"mm")
    panel(p,xs[0],161,152,d.probe[0])
    panel(p,xs[-1],161,152,d.probe[step])
    for x,r in zip(xs[1:4],d.runs,strict=True):
        panel(p,x,161,152,r.probes[index][step-1])
    for i in range(8):
        p.box(28+i*114,331,132+i*114,336,GOOD if i<step else PALE)
    panel(p,102,371,130,d.frames[v.end-1])
    p.text(102,524,"Last training frame",13,NOTE,True,"mm")
    for x,label in zip((199,378,523,663,779,884),("Policy","Court rate","Saved on entry","Entry","Exit","Saved exit"),strict=True):
        p.text(x,375,label,14,NOTE,True,"lm" if x==199 else "mm")
    for j,(r,name,color) in enumerate(zip(d.runs,ARMS,COLORS,strict=True)):
        y = 415+40*j
        p.text(199,y,name,17,color,True)
        p.text(378,y,visit_rate(r,v),15,INK,anchor="mm")
        warm = 0 in r.residents[v.start-1]
        p.box(507,y-11,529,y+11,color if warm else PALE)
        if not warm:
            p.text(518,y,"–",15,NOTE,True,"mm")
        for x,s in zip((663,779,884),(paddle(r,v.start),paddle(r,v.end),paddle(r,v.end,SAVED)),strict=True):
            p.text(x,y,f"{s:.2f}",16,BAD if s<70 else INK,True,"mm")
    p.text(28,566,"A filled square means the paddle writer kept its optimizer history. Scores are %. Saved exit uses confirmed weights.",14,NOTE)
    return p


def scenes(d,pages):
    yield pages[0],6*FPS
    for j in range(len(d.visits)):
        for h in range(1,9):
            yield preview(d,j,h),3 if h<8 else 23
    yield pages[1],6*FPS
    yield pages[2],7*FPS


def render(out,vision,discs,sevenback):
    d = read(out,vision,discs,sevenback)
    pages = exits(d),table(d),detail(d)
    save(out,pages,scenes(d,pages))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","vision","discs","sevenback"):
        parser.add_argument("--"+name,type=Path,required=True)
    render(**vars(parser.parse_args()))
