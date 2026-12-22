"""Task 00346. Compare real training windows and synthetic targets from the old predictor."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import buffer_media as B
from contest_media import means
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from ongoing_media import tick
import return_media as R
from suffix_media import panel
from synapse_media import passes, save
from twokeys_media import HUES
from veto_media import COLORS, title


ARMS = ("Raw","Roll")
DISPLAY = ("Current","Raw","Roll")


def pooled(rms):
    """All contexts contain five equal-sized differences between neighboring planes."""
    if rms.ndim!=1 or not len(rms) or not np.isfinite(rms).all() or np.any(rms<0):
        raise ValueError("Invalid temporal RMS")
    return float(np.sqrt(np.mean(np.square(rms.astype(np.float64)))))


def draw_ticks(writes):
    """Use the cumulative count of applied updates, independent of any rollback."""
    return np.flatnonzero(writes==2)[7::8]+1


def previews(frames,times,raw,roll):
    """Show the real 32 frames of the same update, alongside the two imagined examples."""
    if len(times)<8 or times[0]<1 or times[7]+31>len(frames):
        raise ValueError("No complete first eight examples")
    real = frames[times[:8,None]-1+np.arange(32)]
    for a in (real,raw,roll):
        if a.shape!=(8,32,64,64) or a.dtype!=np.uint8:
            raise ValueError("Incomplete decoded preview")
    return np.stack((real,raw,roll))


def read(out,previous,buffer,arms=ARMS,ticks=None):
    if tuple(arms)!=ARMS:
        raise ValueError("Expected Raw and Roll")
    if ticks is None:
        with np.load(out/"Raw"/"training.npz") as f:
            ticks = [t for t in R.SAVES if t<=len(f["chosen"])]
    if tuple(ticks) not in (R.SEEN,R.SAVES):
        raise ValueError("Incomplete schedule")
    with np.load(previous/"stream.npz") as f:
        labels = f["labels"][:ticks[-1]]
    base = R.run_data(buffer,"Three",ticks,labels)
    book = B.ledger(base.writes,3)
    times = draw_ticks(base.writes)
    phases = B.state(book,ticks[-1])[times-1]
    rms = [json.loads((out/"calibration.json").read_text())["interplane_rms"]]
    runs,clips = [base],[]
    for name in arms:
        folder = out/name
        run = R.run_data(out,name,ticks,labels)
        for key in ("chosen","writes"):
            np.testing.assert_array_equal(getattr(run,key),getattr(base,key))
        B.check(folder,book,ticks)
        with np.load(folder/"dreams.npz") as f:
            np.testing.assert_array_equal(f["tick"],times)
            np.testing.assert_equal(f["rms"].shape,times.shape)
            rms.append(pooled(f["rms"]))
        clips.append(np.load(folder/"preview.npy"))
        runs.append(run)
    frames = np.load(previous/"frames.npy",mmap_mode="r")
    return SimpleNamespace(number=331,ticks=ticks,runs=runs,rms=rms,times=times,phases=phases,
                           cases=R.examples(),preview=previews(frames,times,*clips))


def example(data):
    p = Page()
    text = p.text
    title(p,data,"TEACHER INPUTS",f"Draw 1   ·   tick {data.times[0]:,}","What does the old predictor see during rehearsal?")
    text(28,103,"The current example trains slot 3. Raw and Roll each add one synthetic loss to that same update.",15,NOTE)
    text(144,146,"Context   ·   every fourth frame of 24",15,INK,True)
    text(932,146,"Final 8 frames",15,INK,True,"rm")
    for j,label in enumerate(DISPLAY):
        y = 170+j*97
        text(28,y+22,label,16,HUES[j],True)
        text(28,y+47,"Observed" if not j else "Generated",14,NOTE)
        for k,pos in enumerate(range(3,32,4)):
            x = 179+98*k+(23 if k>=6 else 0)
            panel(p,x,y,74,data.preview[j,0,pos],GOOD if k>=6 else None)
    text(28,474,"Raw uses random codes scaled to past means and deviations. Roll advances the same draw three times.",15,INK,True)
    text(28,508,"Green borders mark the real targets above and the frozen teacher’s forecasts below.",15,NOTE)
    vals = "     ".join(f"{label}  {v:.3f}" for label,v in zip(("Past","Raw","Roll"),data.rms,strict=True))
    text(28,545,"Change between adjacent code planes",15,INK,True)
    text(930,545,vals,16,INK,True,"rm")
    text(28,578,f"Pooled RMS over past accepted contexts or all {len(data.times):,} draws per arm. Less change alone does not imply realism.",14,NOTE)
    return p


def playback(data,i,frame):
    p = Page()
    text = p.text
    target = frame>=24
    title(p,data,"FIRST EIGHT DRAWS",f"Draw {i+1} / 8    ·    tick {data.times[i]:,}",
          "Observed and imagined targets" if target else "Current and imagined contexts")
    for j,label in enumerate(DISPLAY):
        x = 172+308*j
        text(x,119,label,18,HUES[j],True,"mm")
        panel(p,x,152,234,data.preview[j,i,frame],GOOD if target else None)
        desc = ("Observed" if j==0 else "Teacher forecast") if target else ("Recorded","Random codes","Three rollouts")[j]
        text(x,417,desc,16,INK,True,"mm")
    for k in range(32):
        x = 30+28*k+(8 if k>=24 else 0)
        p.box(x,454,x+24,469,(GOOD if k>=24 else NOTE) if k<=frame else R.NEUTRAL)
    text(28,500,"24 input frames",15,NOTE,True)
    text(932,500,"8 target frames",15,GOOD,True,"rm")
    text(28,547,"Each synthetic example trains slot 3 alongside one current window. All three runs take the same optimizer steps.",15,INK)
    text(28,577,"The teacher sees synthetic inputs only. These paired clips have different content by design.",14,NOTE)
    return p


def comparison(row,reference,margin):
    """Apply both guardrails and the corresponding minimum food gain before rounding."""
    delta = tuple(row[k]-reference[k] for k in ("Discs","A","poison"))
    ok = delta[0]>=margin and min(delta[1:])>=-1
    return delta,ok


def trajectory(data):
    p = Page()
    text = p.text
    title(p,data,"VISUAL READOUT",f"{data.ticks[-1]:,} ticks   ·   accuracy (%)","Can rehearsal preserve motion while A keeps learning?")
    text(28,104,"Three uses current observations alone. Raw and Roll consult the teacher every eighth update to slot 3.",15,NOTE)
    xs = np.linspace(137,902,9)
    text(28,166,"Tick",14,NOTE,True)
    for j,label in enumerate(("Food","A","Poison")):
        text(xs[3*j+1],136,label,16,INK,True,"mm")
        for k,run in enumerate(data.runs):
            text(xs[3*j+k],166,run.name,14,HUES[k],True,"mm")
    rows = [means(run,data.ticks)[0] for run in data.runs]
    full = rows[0] is not None
    for i,t in enumerate(data.ticks):
        y = 194+i*(22 if full else 43)
        if i%2:
            p.box(20,y-10,940,y+10,PALE)
        text(28,y,tick(t),14,INK,True)
        for j,k in enumerate(("Discs","A","poison")):
            for h,run in enumerate(data.runs):
                v = run.scores[t]["Key"]["pct"][k]
                text(xs[j*3+h],y,f"{v:.2f}",15,HUES[h],False,"mm")
    if full:
        text(28,511,"Mean",14,INK,True)
        for j,k in enumerate(("Discs","A","poison")):
            for h,row in enumerate(rows):
                text(xs[j*3+h],511,f"{row[k]:.2f}",15,INK,True,"mm")
        text(28,548,"Means cover seven checks from 24k to 48k, each after E. Earlier readings include the first A and Discs visits.",15,NOTE)
    else:
        text(28,515,"The 6k screen cannot establish a late benefit. The first A and Discs visits end at 1k and 2k.",15,NOTE)
    n = len(data.times)
    kept,lost = (int(np.sum(data.phases==s)) for s in (B.KEPT,B.LOST))
    text(28,577,f"Per treatment    {n:,} teacher losses    ·    {kept:,} updates confirmed    ·    {lost:,} discarded    ·    {n-kept-lost:,} still live",15,INK,True)
    return p


def forecast(data,t):
    p = Page()
    text = p.text
    title(p,data,"OPEN FORECASTS",f"After {t:,} ticks","How well does each bank predict real scenes?")
    text(28,105,"First Discs example and first A board at age 3. Slot numbers show which predictor the visual key selected.",15,NOTE)
    xs = (160,336,511,686,862)
    for x,label in zip(xs,("Last input",*(r.name for r in data.runs),"Observed"),strict=True):
        text(x,142,label,15,INK,True,"mm")
    for j,w in enumerate(("Discs","A")):
        y = 165+127*j
        text(28,y+30,w,18,INK,True)
        text(28,y+58,"+8" if j==0 else "+7",15,NOTE,True)
        _,last,right = data.cases[w]
        panel(p,xs[0],y,87,last)
        panel(p,xs[-1],y,87,right,GOOD)
        for x,run in zip(xs[1:-1],data.runs,strict=True):
            slot,frame = run.clips[t,w]
            panel(p,x,y,87,frame)
            text(x,y+107,f"Slot {slot+1}",14,COLORS[slot],True,"mm")
    late = [s for s in data.ticks if 24000<=s<=t]
    xs = (205,307,409,511,613,715,860)
    for x,label in zip(xs,("Food","Poison","A","D","E","A + D","Late passes"),strict=True):
        text(x,450,label,14,NOTE,True,"mm")
    for j,run in enumerate(data.runs):
        y = 480+31*j
        text(28,y,run.name,15,HUES[j],True)
        pct = run.scores[t]["Key"]["pct"]
        for x,k in zip(xs[:-1],("Discs","poison","A","D","E","joint"),strict=True):
            text(x,y,f"{pct[k]:.2f}",15,INK,True,"mm")
        n = sum(passes(run.scores[s]["Key"]["pct"]) for s in late)
        text(xs[-1],y,f"{n}/{len(late)}" if late else "—",15,NOTE if not late else GOOD if n==len(late) else BAD,True,"mm")
    text(28,578,"Scores over all open examples (%)    Late passes require A + D ≥60%, D and E ≥80% and food ≥45% from 24k.",14,NOTE)
    return p


def outcome(data):
    p = Page()
    text = p.text
    title(p,data,"PAIRED DIFFERENCES","Seven late readings   ·   percentage points","Did the extra predictions protect old skills?")
    text(28,115,"Mean change across 24k to 48k, using the same visual reader and update schedule.",16,NOTE)
    rows = [means(run,data.ticks)[0] for run in data.runs]
    xs = (339,462,583,715,858)
    for x,label in zip(xs,("Food","A","Poison","Food needed","Margins"),strict=True):
        text(x,184,label,15,NOTE,True,"mm")
    for j,(a,b,margin) in enumerate(((1,0,2),(2,0,2),(2,1,1))):
        y = 242+67*j
        delta,ok = comparison(rows[a],rows[b],margin)
        if j==1:
            p.box(20,y-29,940,y+29,PALE)
        text(28,y,f"{data.runs[a].name} vs {data.runs[b].name}",17,INK,True)
        for x,v in zip(xs[:3],delta,strict=True):
            text(x,y,f"{v:+.2f}",17,INK,True,"mm")
        text(xs[3],y,f"+{margin:.2f}",17,NOTE,True,"mm")
        text(xs[4],y,"Met" if ok else "Missed",17,GOOD if ok else BAD,True,"mm")
    text(28,451,"Each row also requires A and poison to fall by at most one point. Tests use unrounded values.",16,INK,True)
    text(28,503,"A rollout advantage needs both Roll comparisons. These margins are separate from the four accuracy floors.",15,NOTE)
    text(28,555,"This experiment reuses one trained bank and one stream. Each late measurement follows E.",15,NOTE)
    return p


def scenes(data):
    yield example(data),8*FPS
    for i in range(8):
        for frame in range(32):
            yield playback(data,i,frame),1
    yield forecast(data,1000),4*FPS
    yield forecast(data,2000),4*FPS
    yield trajectory(data),9*FPS
    yield forecast(data,data.ticks[-1]),6*FPS
    if data.ticks[-1]>=24000:
        yield outcome(data),7*FPS


def render(out,previous,buffer,arms=ARMS,ticks=None):
    data = read(out,previous,buffer,arms,ticks)
    save(out,(trajectory(data),example(data),forecast(data,data.ticks[-1])),scenes(data))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","previous","buffer"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--arms",nargs="+",default=ARMS)
    parser.add_argument("--ticks",nargs="+",type=int)
    render(**vars(parser.parse_args()))
