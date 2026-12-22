"""Task 00349. Re-read frozen predictions with an uncertainty cutoff on specialist keys."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import cross_data
import cross_scores
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from folio_eval import decode
from fresh_media import ARMS as DEVELOP
from interleave_inputs import ARMS as TRANSFER, SAVES
from ongoing_media import tick
import return_media as R
from suffix_media import panel
from synapse_eval import fingerprint, selection
from synapse_media import passes, save
from veto_media import COLORS, REFUSED, title


NAMES = ("Nearest","Fallback","Auto")
HUES = (NOTE,"#694b9e","#985521")
LATE = tuple(t for t in SAVES if t>=24000)


def accepted(gains,passed):
    return passed==len(LATE) and gains["joint"]>=2 and all(gains[k]>=-1 for k in ("D","E","Discs","poison"))


def late(rows):
    keys = ("joint","A","D","E","Discs","poison")
    avg = [{k:float(np.mean([rows[t][j][k] for t in LATE])) for k in keys} for j in range(3)]
    delta = {k:avg[1][k]-avg[0][k] for k in keys}
    count = sum(passes(rows[t][1]) for t in LATE)
    return SimpleNamespace(avg=avg,delta=delta,count=count,passed=accepted(delta,count))


def tally(correct,nearest,fallback):
    """A change of slot can help one letter while harming another on the same board."""
    if correct.shape!=nearest.shape or fallback.shape!=nearest.shape:
        raise ValueError("Predictions and targets are not paired")
    before,after = nearest==correct,fallback==correct
    return int((after&~before).sum()),int((before&~after).sum())


def board_index(before,after):
    """Use the first disagreement in archived age then board order, without reading outcomes."""
    changed = np.flatnonzero(before!=after)
    return int(changed[0]) if len(changed) else 0


def readout(keys,record,j,row):
    """Explain the winning key. The actual fallback selection is read from the archive."""
    k = int(record["raw_A_route"][j,row])
    if k==REFUSED:
        return "No key has opened. The visual readers use the base predictor."
    total = record["sums"][j,k].astype(np.float64)
    n = int(record["counts"][j,k])
    norm = float(np.linalg.norm(total))
    similarity = float(total@keys[row])/norm
    if 2*record["high"][j,k]<=n:
        return f"Key {k+1} is familiar. Cosine {similarity:.3f}. The specialist cutoff does not apply."
    cutoff = max(.5,norm/n-.05) if n>=32 else .5
    verdict = "below" if similarity<cutoff else "at or above"
    return f"Key {k+1} is a specialist. Cosine {similarity:.3f} is {verdict} its cutoff of {cutoff:.3f}."


def case(source,name,t,record,j,keys,near,back,score,exam,correct):
    index = board_index(near,back)
    age,board = divmod(index,128)
    with np.load(source/name/f"{t}.npz") as f:
        files = [source/"forecasts"/f"{fingerprint(v)}.npz" for v in f["values"]]
    images,errors = [],[]
    for path in files:
        with np.load(path) as f:
            images.append(f["A_pixels"])
            errors.append(f["A_loss"].sum(-1))
    pixels = np.stack(images)
    auto = np.argmin(errors,axis=0)
    choices = np.stack((near,back,auto))
    routed = pixels[choices,np.arange(len(near))]
    cells = np.broadcast_to(np.arange(16),(*choices.shape,16))
    letters = decode(routed,cells)[0]
    hits = (letters==correct).sum(-1)
    np.testing.assert_allclose(hits.mean(1)*100/16,[r["A"] for r in score],atol=1e-8)
    helped,harmed = tally(correct,*letters[:2])
    last,answer = cross_data.render(np.stack((exam["history"][age,board,-1],exam["future"][age,board,6])))
    return SimpleNamespace(age=age,board=board,count=int((near!=back).sum()),name=name,t=t,
                           explain=readout(keys,record,j,index),images=routed[:,index].copy(),
                           slots=choices[:,index].copy(),right=hits[:,index].copy(),last=last,answer=answer,
                           helped=helped,harmed=harmed,score=score)


def read(out,fresh,interleave,parent,letter):
    with np.load(parent/"keys.npz") as f:
        keys = f["A"]
    exam = cross_data.exam("A")
    truth = cross_scores.targets()["A"][1]["correct"].reshape(-1,16)
    runs,cases = {},{}
    for name in (*DEVELOP,*TRANSFER):
        source = fresh if name in DEVELOP else interleave
        ticks = R.SAVES if name in DEVELOP else SAVES
        old,new = [selection(root,letter,name) for root in (source,out)]
        if tuple(old)!=ticks or tuple(new)!=ticks:
            raise ValueError("Missing readout checkpoint")
        rows,changes = {},{}
        with np.load(source/name/"selection.npz") as f:
            record = {k:f[k] for k in ("counts","high","sums","raw_A_route")}
        for j,t in enumerate(ticks):
            a,b = [json.loads((folder/name/f"score_{t}.json").read_text()) for folder in (source,out)]
            if a["Auto"]!=b["Auto"]:
                raise ValueError("Suffix control changed")
            rows[t] = (a["Key"]["pct"],b["Key"]["pct"],b["Auto"]["pct"])
            changes[t] = {}
            for w in R.WORLDS:
                for routes,scores in ((old,a),(new,b)):
                    np.testing.assert_array_equal(np.bincount(routes[t][w],minlength=3),scores["Key"]["choice"][w])
                changes[t][w] = int((old[t][w]!=new[t][w]).sum())
            if ((name=="Empty" and t in (0,3000,6000,12000,48000)) or
                    (name=="Jitter" and t in (16000,48000))):
                cases[name,t] = case(source,name,t,record,j,keys,old[t]["A"],new[t]["A"],rows[t],exam,truth)
        runs[name] = SimpleNamespace(rows=rows,changes=changes,late=late(rows))
    return SimpleNamespace(number=334,runs=runs,cases=cases)


def example(data,c):
    p = Page()
    text = p.text
    title(p,data,"READOUT EXAMPLE",f"{c.name}    ·    tick {c.t:,}","Should the familiar predictor take this A history?")
    label = "First A history where the two visual readers select different slots" if c.count else "Identical visual selections on A. Showing the first history"
    text(28,104,f"{label}    ·    age {c.age}, board {c.board+1}",15,NOTE)
    text(28,143,c.explain,16,INK,True)
    xs = (109,295,480,665,851)
    for x,s in zip(xs,("Last input",*NAMES,"Actual +7"),strict=True):
        text(x,194,s,16,INK,True,"mm")
    panel(p,xs[0],218,124,c.last)
    panel(p,xs[-1],218,124,c.answer,GOOD)
    for i,x in enumerate(xs[1:4]):
        slot = int(c.slots[i])
        panel(p,x,218,124,c.images[i])
        text(x,369,f"Slot {slot+1}    ·    {c.right[i]}/16",15,COLORS[slot],True,"mm")
    text(28,412,"A across 896 histories",16,INK,True)
    for i,x in enumerate(xs[1:4]):
        text(x,412,f"{c.score[i]['A']:.2f}%",17,HUES[i],True,"mm")
    p.box(28,447,932,499,PALE)
    text(46,473,f"Fallback changed {c.count:,} routes, corrected {c.helped:,} letters and lost {c.harmed:,} previously correct letters.",15,INK,True)
    text(28,535,"Each visual reader runs one selected predictor. Auto compares three errors on frames already observed.",15,NOTE)
    text(28,575,"Age 0 starts a new display. The examples use archived forecasts. The answer is for evaluation only.",14,NOTE)
    return p


def trajectory(data,transfer):
    p = Page()
    text = p.text
    arms = TRANSFER if transfer else DEVELOP
    ticks = SAVES if transfer else R.SAVES
    title(p,data,"TRANSFER" if transfer else "DEVELOPMENT","Paired A + D   ·   percent",
          "Does the fallback transfer to new training schedules?" if transfer else "How much does retrieval change the paired score?")
    text(28,103,"Nearest uses the closest visual key. Fallback can reject a weak specialist match. Auto compares suffix errors.",15,NOTE)
    xs = np.linspace(144,894,len(arms)*3)
    text(28,170,"Tick",14,NOTE,True)
    for i,arm in enumerate(arms):
        text(xs[3*i+1],135,arm,16,INK,True,"mm")
        for j,method in enumerate(NAMES):
            text(xs[3*i+j],170,method,14,HUES[j],True,"mm")
    for i,t in enumerate(ticks):
        y = 196+i*(21 if transfer else 22)
        if i%2:
            p.box(20,y-10,940,y+10,PALE)
        text(28,y,tick(t),14,INK,True)
        for j,arm in enumerate(arms):
            for k,row in enumerate(data.runs[arm].rows[t]):
                text(xs[3*j+k],y,f"{row['joint']:.2f}",15,HUES[k],k==1,"mm")
    text(28,522,"Mean",14,INK,True)
    for i,name in enumerate(arms):
        for j,row in enumerate(data.runs[name].late.avg):
            text(xs[3*i+j],522,f"{row['joint']:.2f}",15,INK,True,"mm")
    text(28,557,"Means use seven checks from 24k through 48k. A pair needs both letters right where their answers differ.",15,NOTE)
    text(28,584,"The same open histories are reused across all schedules. The archived updates and private weights stay fixed.",14,NOTE)
    return p


def outcome(data):
    p = Page()
    text = p.text
    title(p,data,"LATE COMPARISON","24k to 48k   ·   seven readings","Does paired A + D improve without costing other skills?")
    text(28,104,"A specialist must clear its usual write cutoff to win a read if a familiar slot exists. No training history changes.",15,NOTE)
    text(290,146,"Mean paired accuracy (%)",16,INK,True,"mm")
    text(665,146,"Fallback minus nearest (points)",16,INK,True,"mm")
    xs = (188,282,377,470,547,621,695,774,880)
    for x,s in zip(xs,(*NAMES,"A + D","D","E","Food","Poison","Floors"),strict=True):
        text(x,184,s,14,NOTE,True,"mm")
    for j,arm in enumerate((*DEVELOP,*TRANSFER)):
        y = 222+j*42+(18 if j>=2 else 0)
        run = data.runs[arm].late
        if j>=2:
            p.box(20,y-19,940,y+19,PALE)
        text(28,y,arm,16,INK,True)
        for k,row in enumerate(run.avg):
            text(xs[k],y,f"{row['joint']:.2f}",15,HUES[k],k==1,"mm")
        for x,k in zip(xs[3:-1],("joint","D","E","Discs","poison"),strict=True):
            text(x,y,f"{run.delta[k]:+.2f}",15,INK,k=="joint","mm")
        text(xs[-1],y,f"{run.count}/7",15,GOOD if run.count==7 else BAD,True,"mm")
    count = sum(data.runs[k].late.passed for k in TRANSFER)
    text(28,462,f"{count}/3 transfer schedules met all criteria. The shaded rows use new training streams.",16,INK,True)
    text(28,501,"The test needs ≥2 points more mean A + D and at most 1 point lost on D, E, food or poison.",15,NOTE)
    text(28,539,"Each late check also needs ≥60% A + D, ≥80% each on D and E and ≥45% food with fallback.",15,NOTE)
    text(28,578,"Loaded and Empty guided the rule. Every schedule uses the same open exam. Means use unrounded scores.",14,NOTE)
    return p


def scenes(data):
    yield trajectory(data,False),6*FPS
    for t,hold in ((0,3),(3000,6),(6000,4),(12000,4),(48000,4)):
        yield example(data,data.cases["Empty",t]),hold*FPS
    yield trajectory(data,True),8*FPS
    for t in (16000,48000):
        yield example(data,data.cases["Jitter",t]),5*FPS
    yield outcome(data),9*FPS


def render(out,fresh,interleave,parent,letter):
    data = read(out,fresh,interleave,parent,letter)
    save(out,(outcome(data),example(data,data.cases["Empty",3000]),trajectory(data,True)),scenes(data))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","fresh","interleave","parent","letter"):
        parser.add_argument("--"+name,type=Path,required=True)
    render(**vars(parser.parse_args()))
