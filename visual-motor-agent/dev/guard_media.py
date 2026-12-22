"""Task 00358. Delay key changes until a complete block has survived another block."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import buffer_media as B
import competition_inputs
import cross_data
import cross_discs
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
import fourth_eval
from fourth_media import rate
import nearby_inputs
from ongoing_media import tick
from repack_media import HUES
from resident_media import PERIOD, SLOTS, WORLDS
import return_media as R
from suffix_media import panel
from synapse_media import save
from veto_media import REFUSED, title


def accounting(writes,n):
    """Key buffers start empty, even if the rolling weight trajectory continues."""
    if n not in (3,4) or writes.ndim!=1 or (writes>n).any():
        raise ValueError("Invalid writer sequence")
    eligible = (writes<n) if n==3 else np.isin(writes,[1,3])
    book = B.ledger(np.where(eligible,writes,n),n)
    promoted = (book.run>=64)&(book.run%32==0)
    included = B.state(book,len(writes))==B.KEPT
    if included.sum()!=32*promoted.sum():
        raise ValueError("Incomplete key confirmation")
    return book.run,promoted,included


def branch(name,out,source,prior,summary):
    arrival = name=="Arrival"
    n = 3 if arrival else 4
    folder = source/("Cede" if arrival else "Replace")
    with np.load(folder/"selection.npz") as reference, np.load(out/name/"selection.npz") as f:
        keys = np.stack((reference["chosen"],f["chosen"]))
        writes = np.stack((reference["writes"],f["writes"]))
        run,promoted,incorporated = accounting(writes[1],n)
        np.testing.assert_array_equal(incorporated,f["incorporated"])
        np.testing.assert_array_equal(promoted,f["promoted"])
    immediate = np.isin(keys[0],(1,2,3) if arrival else (2,4))
    row = summary["results"][name]
    for policy,used in (("Immediate",immediate),("Guard",incorporated)):
        if sum(row[policy][k] for k in ("correct","wrong","mixed"))!=used.sum():
            raise ValueError("Key counts disagree with assignments")
    frames = np.load(source/"frames.npy",mmap_mode="r")
    np.testing.assert_array_equal(frames[:31],np.load(prior/"frames.npy",mmap_mode="r")[-31:])
    if arrival:
        labels = np.full(len(immediate),5,np.uint8)
    else:
        with np.load(source/"stream.npz") as f:
            labels = f["labels"]
    full = np.pad(labels,(31,0),constant_values=4 if arrival else 5)
    return SimpleNamespace(name=name,n=n,summary=row,keys=keys,writes=writes,full=full,frames=frames,
                           run=run,immediate=immediate,promoted=promoted)


def read(out,nearby,resident,relative,repack,parent,cal):
    summary = json.loads((out/"summary.json").read_text())
    arms = (branch("Arrival",out,nearby,relative,summary),branch("Return",out,resident,repack,summary))
    return SimpleNamespace(number=343,arms=arms)


def events(a):
    """Show the opening, first isolated F proposal to D and the first promotion by each writable destination."""
    times = set(range(0,96,2))
    markers = set()
    if a.name=="Arrival":
        proposals = np.flatnonzero(a.immediate[31:])+31
        if len(proposals):
            markers.add(int(proposals[0]))
    else:
        for k in (1,3):
            held = np.flatnonzero(a.promoted&(a.writes[1]==k))
            if len(held):
                i = int(held[0])
                markers.add(i)
                start = i-i%PERIOD
                times.update(range(start,min(start+142,len(a.run)),3))
    for i in markers:
        times.update(range(max(0,i-6),min(len(a.run),i+7)))
    return sorted(times),markers


def event(d,a,i):
    p = Page()
    text = p.text
    world = WORLDS[a.full[31+i]]
    title(p,d,a.name.upper(),f"Tick {i+1:,}    ·    {world}","Do the observed frames enter the routing key?")
    for j,delta in enumerate((-31,-26,-22,-17,-13,-8,-7,0)):
        x = 78+j*111+(20 if j>=6 else 0)
        idx = i+31+delta
        label = WORLDS[a.full[idx]]
        hue = NOTE if label!=world else GOOD
        panel(p,x,99,74,a.frames[idx],hue)
        text(x,196,label,14,hue,True,"mm")
    text(28,232,"6 of 24 observed frames",15,INK,True)
    text(932,232,"First and last of 8 targets",15,INK,True,"rm")
    for x,label in ((249,"Proposed"),(495,"Weight update"),(735,"Key change"),(883,"Added")):
        text(x,272,label,14,NOTE,True,"mm")
    for j,label in enumerate(("Immediate","Guard")):
        y = 319+j*62
        text(28,y,label,16,INK,True)
        proposal = int(a.keys[j,i])
        for x,active in ((249,proposal-1 if proposal!=REFUSED else -1),(495,int(a.writes[j,i]))):
            for k in range(a.n):
                u = x+(k-(a.n-1)/2)*49
                p.box(u-21,y-17,u+21,y+17,HUES[k] if k==active else R.NEUTRAL)
                text(u,y,("Court","D","E","F")[k],13,"white" if k==active else NOTE,True,"mm")
        now = 32*int(a.promoted[i]) if j else int(a.immediate[i])
        total = 32*a.promoted[:i+1].sum() if j else a.immediate[:i+1].sum()
        text(735,y,f"+{now}" if now else "—",17,GOOD if now else NOTE,True,"mm")
        text(883,y,f"{total:,}",16,INK,True,"mm")
    run = int(a.run[i])
    text(28,445,f"Guard    ·    {run} consecutive eligible writes     ·     {run%32} in progress     ·     {32 if run>=32 else 0} pending",16,INK,True)
    text(28,496,"Guard accepts the previous 32 signatures only after 32 more writes by the same specialist. A break clears both sums.",14,NOTE)
    text(28,545,"Court denotes Breakout. Gray means no private slot. Added counts all signatures incorporated so far.",14,NOTE)
    text(28,578,"Shown in order    ·    opening, first later Arrival admission and first Return promotion for each eligible specialist.",14,NOTE)
    return p


def contributions(d):
    p = Page()
    text = p.text
    title(p,d,"KEY CONTRIBUTIONS","Counts of training windows","Do confirmed keys reject mixed and wrong inputs?")
    text(28,105,"Mixed uses all 32 frames of the example. Only 24 determine its key. Wrong means another world's key received it.",14,NOTE)
    xs = (305,421,535,654,770,885)
    for x,s in zip(xs,("Correct","Mixed","Wrong","Proposal Δ","Write Δ","Read Δ"),strict=True):
        text(x,150,s,14,NOTE,True,"mm")
    for i,a in enumerate(d.arms):
        row = a.summary
        for j,k in enumerate(("Immediate","Guard")):
            y = 187+i*91+j*37
            if j:
                p.box(20,y-16,940,y+16,PALE)
            text(28,y,a.name,15,INK,True)
            text(135,y,k,15,INK,True)
            vals = [row[k][w] for w in ("correct","mixed","wrong")]
            vals.extend((row["chosen_changed"],row["writes_changed"],row["queries_changed"]) if j else (None,None,None))
            for x,v in zip(xs,vals,strict=True):
                text(x,y,"—" if v is None else f"{v:,}",15,INK,True,"mm")
    text(28,354,"Δ counts changed proposals, weight updates and open selections against Immediate. No new weights were trained.",14,NOTE)
    text(28,393,"Arrival",16,INK,True)
    text(136,393,"F followed Breakout for 6,000 ticks. D, E and Breakout keys could change.",15,INK)
    text(28,433,"Return",16,INK,True)
    text(136,433,"Six worlds alternated for 48,000 ticks. Only D and F keys could change.",15,INK)
    text(28,495,"Additional state    ·    two sums × 4,096 float32 entries = 32,768 bytes",17,GOOD,True)
    text(28,542,"The sums store signatures together. A partial sum and one complete block are held while waiting for confirmation.",14,NOTE)
    text(28,574,"Both runs start with empty key buffers. The inherited weight history is unchanged. Labels are used only for scoring.",14,NOTE)
    return p


def details(d):
    p = Page()
    text = p.text
    title(p,d,"DESTINATIONS","Immediate → Guard","Which specialists keep receiving updates?")
    text(28,105,"Each pair shows the original policy followed by the delayed one. Angles measure movement from each opening key.",14,NOTE)
    xs = (308,450,573,712,870)
    for x,name in zip(xs,("Correct","Mixed","Wrong","Angle (°)","Weights kept"),strict=True):
        text(x,155,name,14,NOTE,True,"mm")
    j = 0
    for a in d.arms:
        row = a.summary
        for w in SLOTS[:a.n]:
            y = 195+j*39
            if j%2:
                p.box(20,y-17,940,y+17,PALE)
            text(28,y,a.name,15,INK,True)
            text(124,y,w,15,INK,True)
            for x,k in zip(xs,("correct","mixed","wrong","angle","retained"),strict=True):
                vals = [row[m]["by_slot"][w][k] for m in ("Immediate","Guard")]
                pair = [f"{v:.3f}" if k=="angle" else f"{v:,}" for v in vals]
                text(x,y," → ".join(pair),14,INK,False,"mm")
            j += 1
    text(28,480,"Correct, mixed and wrong count key contributions. Weights kept counts correct weight updates that would survive.",14,NOTE)
    text(28,522,"Each Return specialist needs at least 95% of its prior correct weight updates, with no mixed or wrong key changes.",14,NOTE)
    text(28,568,"In Return, Breakout and E can update weights while their routing keys remain fixed.",15,INK,True)
    return p


def history(w,index):
    if w in ("A","D","E","F"):
        case = (competition_inputs.exam() if w=="E" else nearby_inputs.exam() if w=="F" else cross_data.exam(w))
        return cross_data.render(case["history"].reshape(-1,24,16)[index])
    source = fourth_eval.cases if w=="Breakout" else cross_discs.cases
    return source()[0][index]


def destination(n,k):
    return "Frozen base" if k==n else f"{SLOTS[k]} specialist"


def disagreement(d,a):
    p = Page()
    text = p.text
    row = a.summary
    q = row["first_query"]
    title(p,d,a.name.upper(),f"Tick {q['tick']:,}   ·   open row {q['row']}","What does the first changed read look like?")
    pages = history(q["world"],q["row"])
    for x,i in zip((132,364,596,828),(0,7,14,23),strict=True):
        panel(p,x,119,143,pages[i])
        text(x,288,f"Seen frame {i+1}",15,NOTE,True,"mm")
    text(28,332,f"Same {q['world']} history    ·    first differing open selection in the saved readings, using zero-based row numbers.",15,INK,True)
    for x,name,k in ((249,"Immediate","before"),(705,"Guard","after")):
        p.box(x-213,374,x+213,467,PALE)
        text(x,398,name,15,NOTE,True,"mm")
        text(x,434,destination(a.n,q[k]),20,INK,True,"mm")
    text(28,513,"A different reader can give a different answer even if every training update is unchanged.",16,INK,True)
    text(28,561,"The diagnostic uses the original forecasts. The changed selection requires a fresh run before acceptance.",15,NOTE)
    return p


def scores(d):
    p = Page()
    text = p.text
    title(p,d,"OPEN READS","Recorded forecasts    ·    percent","Does delaying the key stabilize the paddle?")
    early,late = (a.summary for a in d.arms)
    text(28,112,"Return    ·    paddle at +8",17,INK,True)
    xs = np.linspace(271,841,4)
    for x,s in zip(xs,("Immediate live","Guard live","Immediate kept","Guard kept"),strict=True):
        text(x,148,s,14,NOTE,True,"mm")
    if not late["writes_changed"]:
        for j,t in enumerate(range(24000,48001,4000)):
            y = 180+28*j
            if j%2:
                p.box(20,y-13,940,y+13,PALE)
            text(28,y,tick(t),15,INK,True)
            vals = [rate(late[key][str(t)][mode],"paddle") for mode in ("live","permanent")
                    for key in ("baseline_scores","scores")]
            for x,v in zip(xs,vals,strict=True):
                text(x,y,f"{v:.2f}",15,BAD if v<70 else INK,True,"mm")
    else:
        text(28,250,"Return writes changed. Previous forecasts cannot measure these weights.",16,BAD,True)
    text(28,382,"Kept uses confirmed weights only. Red marks readings below the 70% floor.",14,NOTE)
    text(28,428,"Arrival    ·    paired D + F at 6k on 2,688 conflicting cells",17,INK,True)
    if not early["writes_changed"]:
        vals = [early[k]["6000"]["live"]["pct"]["DF"] for k in ("baseline_scores","scores")]
        text(28,470,f"Original {vals[0]:.2f}%     ·     Guard diagnostic {vals[1]:.2f}%     ·     {early['queries_changed']:,} changed reads across all ticks",16,INK,True)
    else:
        text(28,470,"Arrival writes changed. The new trajectory requires training.",15,BAD,True)
    text(28,524,"These are routing checks. Only identical write schedules permit reusing the saved predictions from each slot.",14,NOTE)
    text(28,567,"Any change to the writes or read selections requires a fresh run before acceptance.",15,INK,True)
    return p


def scenes(d):
    for a in d.arms:
        times,markers = events(a)
        for i in times:
            yield event(d,a,i),FPS if i in markers else 1
    yield contributions(d),8*FPS
    yield details(d),8*FPS
    for a in d.arms:
        if a.summary["first_query"]:
            yield disagreement(d,a),6*FPS
    yield scores(d),8*FPS


def render(out,nearby,resident,relative,repack,parent,cal):
    d = read(out,nearby,resident,relative,repack,parent,cal)
    save(out,(contributions(d),details(d),scores(d)),scenes(d))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","nearby","resident","relative","repack","parent","cal"):
        parser.add_argument("--"+name,type=Path,required=True)
    render(**vars(parser.parse_args()))
