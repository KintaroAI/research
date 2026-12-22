"""Task 00352. Separate the consequences of a relative admission test at training and readout."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

import cede_eval as E
import cede_media as C
import cross_discs
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from fourth_media import COURT, rate
from ongoing_media import tick
import return_media as R
from suffix_media import panel
from synapse_eval import fingerprint, targets
from synapse_media import passes, save
from veto_media import COLORS, REFUSED, title


def admissions(keys,writes,rescued):
    """Admitting a history to the key sum does not guarantee an optimizer update."""
    if (keys.shape!=writes.shape or writes.shape!=rescued.shape or rescued.dtype!=bool or
            np.any(rescued & (keys==REFUSED))):
        raise ValueError("Invalid admission history")
    return int(rescued.sum()),int((rescued&(writes<3)).sum())


def rescore(out,data,base):
    """Use both readers on the exact same decoded checkpoint and the same open histories."""
    paths = {}
    for run in data.runs:
        folder = out/run.name
        with np.load(folder/"selection.npz") as f:
            run.rescued = f["rescued"]
            run.old = {w:f["original_"+w+"_route"] for w in C.WORLDS}
            run.current = {w:f[w+"_route"] for w in C.WORLDS}
        admissions(run.keys,run.writes,run.rescued)
        for t in data.ticks:
            with np.load(folder/f"{t}.npz") as f:
                values = list(f["values"])
            if run.when and run.when<=t:
                values.append(base)
            paths[run.name,t] = tuple(out/"forecasts"/f"{fingerprint(v)}.npz" for v in values)

    def unpack(path):
        with np.load(path) as f:
            return E.unpack(f)

    truth = targets()
    cross_discs.cases()
    unique = sorted({p for files in paths.values() for p in files})
    with ThreadPoolExecutor(max_workers=4) as pool:
        decoded = dict(zip(unique,pool.map(unpack,unique),strict=True))
    for run in data.runs:
        run.original = {}
        for j,t in enumerate(data.ticks):
            slots = [decoded[p] for p in paths[run.name,t]]
            for routes in (run.current,run.old):
                key = {w:r[j] for w,r in routes.items()}
                result = E.table(slots,key,truth,run.scores[t]["Copy"])["Key"]
                if routes is run.current:
                    if result!=run.scores[t]["Key"]:
                        raise ValueError("Current scores do not reproduce")
                else:
                    run.original[t] = result


def read(out,fresh,discs,previous,cede,arms=C.ARMS,ticks=None):
    data = C.read(out,fresh,discs,previous,arms,ticks)
    data.number = 337
    data.safety = json.loads((out/"safety.json").read_text())
    with np.load(fresh/"Empty"/"training.npz") as f:
        prefix = f["chosen"]
    with np.load(fresh/"Empty"/"0.npz") as f:
        base = f["values"][0]
    rescore(out,data,base)
    old = np.load(cede/"frames.npy",mmap_mode="r")
    np.testing.assert_array_equal(data.frames[:6031],old[:6031])
    data.control = C.arm(cede,"Cede",C.SHORT,base,prefix)
    for run in data.runs:
        run.early = C.counts(prefix,run.writes[:6000])
    return data


def event(data,t):
    p = Page()
    text = p.text
    title(p,data,"ADMISSION",f"Breakout tick {t:,}","Which examples can now train a slot?")
    i = t-1
    for j,offset in enumerate(range(-28,1,4)):
        x = 80+j*111+(20 if j>=6 else 0)
        pos = i+offset
        panel(p,x,98,74,data.frames[31+pos],GOOD if pos>=0 else COLORS[2])
        text(x,193,"Court" if pos>=0 else "E",14,NOTE,True,"mm")
    text(28,229,"24 observed frames   ·   every fourth frame shown",15,INK,True)
    text(932,229,"8 training targets",15,INK,True,"rm")
    for x,label in ((243,"Chosen key"),(460,"Writing slot"),(665,"Exception"),(860,"Updates")):
        text(x,274,label,15,NOTE,True,"mm")
    for j,run in enumerate((data.control,*data.runs)):
        y = 317+56*j
        text(28,y,"Old Cede" if j==0 else run.name,16,INK,True)
        for x,n,active in ((243,4,run.keys[i]),(460,3,run.writes[i])):
            for k in range(n):
                u = x+(k-(n-1)/2)*39
                p.box(u-15,y-15,u+15,y+15,COLORS[k] if k==active else R.NEUTRAL)
                text(u,y,str(k+1),15,"white" if k==active else NOTE,True,"mm")
        used = j>0 and run.rescued[i]
        text(665,y,"Admit" if used else "—",16,GOOD if used else NOTE,True,"mm")
        text(860,y,f"{(run.writes[:t]<3).sum():,}",16,INK,True,"mm")
    text(28,494,"An otherwise rejected specialist needs cosine ≥0.50 and at least twice the cosine of every rival.",16,INK,True)
    text(28,534,"World labels are for display only. An admission updates the key. A new writer needs 32 consecutive proposals.",14,NOTE)
    text(28,572,"Old Cede is the previous policy. Full and Cede use the exception. Only a Cede bank can release a slot.",14,NOTE)
    return p


def impact(data):
    p = Page()
    text = p.text
    title(p,data,"MATCHED AT 6K","Same first 6,000 ticks","How much changed in training and in retrieval?")
    text(28,105,"Old Cede used the original cutoff. Full and Cede admit an uncontested specialist above the absolute floor.",15,NOTE)
    xs = (260,428,593,749,883)
    for x,label in zip(xs,("Exceptions","Wrote on tick","All writes","Confirmed","Mixed kept"),strict=True):
        text(x,149,label,14,NOTE,True,"mm")
    for j,r in enumerate((data.control,*data.runs)):
        y = 184+j*32
        if j==2:
            p.box(20,y-15,940,y+15,PALE)
        text(28,y,"Old Cede" if not j else r.name,16,INK,True)
        stats = r.early if j else r.stats
        pair = admissions(r.keys[:6000],r.writes[:6000],r.rescued[:6000]) if j else (None,None)
        for x,v in zip(xs,(*pair,stats.applied,stats.kept,stats.mixed),strict=True):
            text(x,y,"—" if v is None else f"{v:,}",15,INK,True,"mm")
    text(28,281,"The first two columns count exceptional admissions and the subset with a simultaneous update.",14,NOTE)
    old,new = data.control,data.runs[1]
    rows = (("Old Cede",old.scores[6000]["Key"],old.scores[6000]["First"]),
            ("New bank, old reader",new.original[6000],new.scores[6000]["First"]),
            ("New bank, new reader",new.scores[6000]["Key"],new.scores[6000]["First"]))
    xs = (317,453,591,724,865)
    for x,label in zip(xs,("Slot 1 reads","Paddle","Force 1 pad","Ball","A + D"),strict=True):
        text(x,334,label,14,NOTE,True,"mm")
    for j,(label,row,forced) in enumerate(rows):
        y = 373+j*39
        text(28,y,label,15,INK,True)
        vals = [f"{row['choice'][COURT][0]:,}"]+[f"{x:.2f}%" for x in
                (rate(row,"paddle"),rate(forced,"paddle"),rate(row),row["pct"]["joint"])]
        for x,v in zip(xs,vals,strict=True):
            text(x,y,v,15,INK,True,"mm")
    text(28,508,"The new bank changes both weights and key sums. Only the last two rows hold the entire bank fixed.",15,NOTE)
    text(28,548,"Force 1 uses slot 1 on every court history. Reads count the visual selections of that slot out of 1,024.",15,NOTE)
    return p


def trajectory(data):
    p = Page()
    text = p.text
    title(p,data,"CEDE","Open accuracy (%)","Can a stronger writer learn the ball and the paddle?")
    text(28,104,"Each row uses one checkpoint. Old and New apply the two visual readers. Force uses slot 1 on every court history.",14,NOTE)
    xs = np.linspace(130,907,10)
    for x,label in ((xs[1],"Paddle +8"),(xs[4],"Ball +8"),(xs[7]+42,"New reader")):
        text(x,137,label,16,INK,True,"mm")
    text(28,169,"Tick",14,NOTE,True)
    for x,s in zip(xs,("Old","New","Force","Old","New","Force","D","E","A + D","Food"),strict=True):
        text(x,169,s,14,NOTE,True,"mm")
    run = data.runs[1]
    late = [t for t in data.ticks if t>=24000]
    for j,t in enumerate(data.ticks):
        y = 198+j*(25 if late else 54)
        if j%2:
            p.box(20,y-12,940,y+12,PALE)
        text(28,y,tick(t),14,INK,True)
        new = run.scores[t]["Key"]
        vals = [rate(r,obj) for obj in ("paddle","ball") for r in (run.original[t],new,run.scores[t]["First"])]
        vals.extend(new["pct"][w] for w in ("D","E","joint","Discs"))
        for i,(x,v) in enumerate(zip(xs,vals,strict=True)):
            text(x,y,f"{v:.2f}",15,C.HUES[1] if i in (1,4) else INK,i in (1,4),"mm")
    start = run.scores[0]
    copy = start["Copy"]
    if late:
        kept = sum(passes(run.scores[t]["Key"]["pct"]) and rate(run.scores[t]["Key"],"paddle")>=70 for t in late)
        gain = sum(C.ball_gain(run.scores[t]["Key"],start["Key"],copy) for t in late)
        text(28,512,f"Late checks    ·    Retention and paddle ≥70%   {kept}/7     ·     Ball ≥2 points over both opening and copy   {gain}/7",15,INK,True)
    else:
        text(28,486,"Only the 6k screen is available. Continuation needs recruitment, 40% paddle and all retention floors.",15,INK,True)
    text(28,547,f"Copying the last frame scores {rate(copy,'paddle'):.2f}% paddle and {rate(copy):.2f}% ball. Both targets allow two pixels of error.",15,NOTE)
    text(28,578,"Retention needs A + D ≥60%, D and E ≥80%, and food ≥45%. A pair requires both letters on conflicts.",14,NOTE)
    return p


def safety(data):
    p = Page()
    text = p.text
    title(p,data,"ROUTING CHECKS","Earlier recordings    ·    no weight updates","Could unfamiliar letters enter the D specialist?")
    row = data.safety["E"]
    text(28,107,"D was the only high-error specialist in the earlier bank. The E windows are pure, with no transition frames.",15,NOTE)
    text(28,151,"Cutoff",15,NOTE,True)
    for x,label in zip((376,548,698,846),("Previously in","Newly in","Total in","D writes"),strict=True):
        text(x,151,label,14,NOTE,True,"mm")
    for j,(name,old,extra,writes) in enumerate((("Original radius","Radius","rescued","writes"),
                                              ("Radius minus 0.05","current","current_rescued","current_writes"))):
        y = 190+42*j
        text(28,y,name,16,INK,True)
        for x,n in zip((376,548,698,846),(row[old],row[extra],row[old]+row[extra],row[writes]),strict=True):
            text(x,y,f"{n:,}",16,INK if x!=846 else BAD if n else GOOD,True,"mm")
    text(28,276,f"Admissions use {row['total']:,} histories against a frozen bank. D writes count the {row['live_total']:,} pure windows in the first 6k with moving keys.",14,NOTE)
    text(28,331,"Changes in visual selections on earlier schedules",17,INK,True)
    entries = data.safety["visual"]
    for j,name in enumerate(("Loaded","Empty","Fixed","Shuffled","Jitter")):
        x = 28+j*183
        p.box(x,359,x+171,437,PALE)
        text(x+85,380,name,15,NOTE,True,"mm")
        r = entries[name]
        text(x+85,412,f"{r['changed']:,} / {r['total']:,}",15,INK,True,"mm")
    ok = bool(data.safety["passed"])
    word = "No pure E update reached D." if ok else "Pure E would update D. Reject general use."
    text(28,481,word,17,GOOD if ok else BAD,True)
    text(28,525,"These checks reconstruct writer timing and reader choices only. No prediction scores were used for routing.",14,NOTE)
    text(28,566,"These examples informed the rule. Independent streams are still needed.",15,NOTE)
    return p


def moments(run):
    """Keep the handoff and first exception in view, including a gap between them."""
    ticks = set(range(1,97))
    extra = np.flatnonzero(run.rescued[:6000])
    for t in (run.when,int(extra[0])+1 if len(extra) else None):
        if t is not None and t<=6000:
            ticks.update(range(max(1,t-12),min(6000,t+12)+1))
    return sorted(ticks)


def scenes(data):
    yield C.forecast(data,0),3*FPS
    for t in moments(data.runs[1]):
        yield event(data,t),1
    yield impact(data),8*FPS
    yield C.forecast(data,6000),4*FPS
    if data.ticks[-1]>6000:
        for h in range(1,9):
            yield C.forecast(data,data.ticks[-1],h),FPS//2
    yield trajectory(data),9*FPS
    yield C.comparison(data),7*FPS
    yield safety(data),9*FPS


def render(out,fresh,discs,previous,cede,arms=C.ARMS,ticks=None):
    data = read(out,fresh,discs,previous,cede,arms,ticks)
    save(out,(trajectory(data),impact(data),safety(data)),scenes(data))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","fresh","discs","previous","cede"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--arms",nargs="+",default=C.ARMS)
    parser.add_argument("--ticks",nargs="+",type=int)
    render(**vars(parser.parse_args()))
