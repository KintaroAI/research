"""Task 00327. Contrast the view used to store a key with the unchanged open read."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

import cross_data
from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, Page
import readme_images as P
from suffix_media import panel
from tempo_inputs import CONDITIONS, N
from tempo_media import BAD, GROUPS, example, mark_counts
from tempo_run import BLOCKS, ORDERS, WORLDS


SUITES = ("Develop","Fresh")
METHODS = ("Raw","Aligned")
SIZES = np.array([896,896,1024])
CASE = CONDITIONS.index("8 age 0")
HUES = ("#375493",GOOD)


def writer_views(frames,eligible):
    """Use the same 24 real frames in both variants if retiming is unavailable."""
    starts = np.flatnonzero(np.any(frames[1:]!=frames[:-1],axis=(1,2)))+1
    ok = len(starts)>=4 and np.min(np.diff(starts[-4:]))>=4
    if ok!=eligible:
        raise ValueError("Incorrect retiming eligibility")
    raw = frames[:24]
    if not ok:
        return raw,raw
    pages = frames[np.r_[starts[-4]-1,starts[-4:]]]
    return raw,np.repeat(pages,[6,7,7,7,5],axis=0)[:24]


def fixed_case(open_a,mapping):
    """First Raw miss in the vm311 eight-frame, age-zero, D-first order."""
    raw = open_a[0,CASE,0,0]
    matches = raw==mapping[0,CASE,0,0,0]
    if matches.sum()!=787:
        raise ValueError("Expected the archived 787 of 896 open A hits")
    index = int(np.flatnonzero(~matches)[0])
    slots = open_a[:,:,0,:,index]
    labels = np.take_along_axis(np.argsort(mapping[:,:,0]),slots[...,None],axis=-1)[...,0]
    return index,slots,labels


def outcomes(summary,chosen,reads):
    shape = (2,len(CONDITIONS),len(ORDERS),2)
    errors,opened,mapping = np.zeros((3,*shape,3),int)
    longest,abandoned = np.zeros((2,*shape),int)
    passed = np.zeros(shape,bool)
    for s,name in enumerate(SUITES):
        report = summary[name]
        for i,condition in enumerate(report["results"]):
            for j,order in enumerate(ORDERS):
                labels = np.concatenate([BLOCKS[k] for k in order])//N
                for k,row in enumerate(condition[j]):
                    key = (s,i,j,k)
                    mapping[key] = row["mapping"]
                    hit = chosen[key]==mapping[key][labels]
                    np.testing.assert_array_equal(np.bincount(labels[hit],minlength=3),row["correct"])
                    errors[key] = N-np.array(row["correct"])
                    opened[key] = [(reads[w][key]==slot).sum() for w,slot in zip(WORLDS,mapping[key],strict=True)]
                    np.testing.assert_array_equal(opened[key],row["open"])
                    longest[key],abandoned[key] = row["longest"],row["abandoned"]
                    passed[key] = row["passed"]
        for k,method in enumerate(METHODS):
            for field,table in (("passes",passed),("errors",errors)):
                np.testing.assert_array_equal(report[field][method],
                                              [table[s,:8,:,k].sum(),table[s,8:,:,k].sum()])
    assigned = (100*errors<=N).all(-1)&(longest<=2)
    identified = (100*opened>=95*SIZES).all(-1)
    np.testing.assert_array_equal(passed,assigned&identified)
    if errors[0,CASE,:,0].any():
        raise ValueError("The development control must reproduce perfect assignment")
    return SimpleNamespace(errors=errors,opened=opened,assigned=assigned,identified=identified,
                           longest=longest,passed=passed,abandoned=abandoned,
                           changes=(chosen[:,:,:,0]!=chosen[:,:,:,1]).sum(axis=(1,2,3)),
                           reference=fixed_case(reads["A"],mapping))


def read(out):
    summary = json.loads((out/"summary.json").read_text())
    with np.load(out/"routes.npz") as f:
        data = outcomes(summary,f["chosen"],{w:f[w] for w in WORLDS})
        data.mark_errors = mark_counts(f["flags"]).sum(1)
    with np.load(out/"inputs.npz") as f:
        age,durations = f["age"][:,0],f["durations"][:,0]
        boards,digest,eligible = f["boards"][:,0],f["sha256"][:,:,0],f["eligible"][:,:,0]
    data.age = age
    data.views = {}
    for s,board in enumerate(boards):
        for i in range(len(CONDITIONS)):
            frames,_ = example(board,durations[i],age[i],digest[s,i])
            data.views[s,i] = writer_views(frames,eligible[s,i])
    index = data.reference[0]
    data.open_case = cross_data.render(cross_data.exam("A")["history"].reshape(-1,24,16)[index])
    return data


def sample(data,s,i):
    p = Page()
    text = p.text
    index,slots,labels = data.reference
    text(28,26,"VM 00312    /    "+SUITES[s].upper()+"    /    FIRST A BOARD",14,GOOD,True)
    text(932,26,"First order    ·    D → Discs → A → D",15,NOTE,True,"rm")
    clock = f"{CONDITIONS[i][0]} frames per display" if 0<i<22 else CONDITIONS[i]
    text(28,67,f"{clock}    ·    Starting age {data.age[i]}",25,INK,True)
    text(28,103,"Raw builds its key from frames 1–24. Aligned uses the first 24 retimed frames when possible.",15,NOTE)
    text(28,149,"Writer key",15,NOTE,True)
    text(371,149,"Every fourth frame of the key",15,NOTE,True,"mm")
    for x,title in ((701,"Assigned A"),(857,"Open A")):
        text(x,149,title,15,NOTE,True,"mm")
    for k,label in enumerate((*METHODS,"Open A")):
        y = 177+104*k
        color = HUES[k] if k<2 else NOTE
        text(28,y+35,label,17,color,True)
        frames = data.views[s,i][k] if k<2 else data.open_case
        for z,image in enumerate(frames[3::4]):
            panel(p,170+80*z,y,65,image,color)
        if k<2:
            correct = N-data.errors[s,i,0,k,0]
            opened = data.opened[s,i,0,k,0]
            text(701,y+35,f"{correct}/{N}",17,GOOD if 100*correct>=99*N else BAD,True,"mm")
            text(857,y+35,f"{opened}/896",17,GOOD if 100*opened>=95*896 else BAD,True,"mm")
        else:
            for m,name in enumerate(METHODS):
                w = labels[s,i,m]
                text(639,y+16+35*m,f"{name}    ·    slot {slots[s,i,m]+1}    →    {WORLDS[w]}",15,
                     GOOD if w==0 else BAD,True)
    text(28,480,"Both lookups use the same 24-frame history at its original speed.",15,INK,True)
    text(28,514,f"Open case {index+1} is the first A miss for Raw on the original eight-frame, age-zero schedule in this order.",14,NOTE)
    text(28,545,"The two counts above include every A assignment in this order and all 896 open A histories.",14,NOTE)
    text(28,574,"Slots are matched once per order. The familiarity marks are identical for Raw and Aligned.",14,NOTE)
    return p


def cells(data):
    """Across the six orders per clock, count all errors and show the weakest lookup."""
    wrong = data.errors.sum((2,4))
    weakest = (100*data.opened/SIZES).min((2,4))
    return wrong,weakest,data.assigned.all(2),data.identified.all(2)


def grid(data):
    p = Page()
    text = p.text
    wrong,weakest,writes,reads = cells(data)
    text(28,25,"VM 00312    /    ALL CLOCKS",14,GOOD,True)
    text(932,25,"Pair    ·    assignment errors   /   weakest open %",15,NOTE,True,"rm")
    text(28,61,"Where does lookup fail despite correct assignments?",25,INK,True)
    for g,(heading,indices) in enumerate(GROUPS):
        left,top = 27+465*(g%2),96+221*(g//2)
        text(left,top,heading,14,INK,True)
        for s,name in enumerate(SUITES):
            center = left+161+188*s
            text(center+17,top,name,14,GOOD,True,"mm")
            for k,label in enumerate(METHODS):
                text(center-47+94*k,top+23,label,13,NOTE,True,"mm")
        for r,i in enumerate(indices):
            y = top+46+21*r
            label = "Random" if not i else f"Draw {r+1}" if g==3 else f"Age {r-int(g==0)}"
            text(left,y,label,13,INK,True)
            for s in range(2):
                for k in range(2):
                    key = (s,i,k)
                    x = left+114+188*s+94*k
                    for h,(value,ok) in enumerate(((str(wrong[key]),writes[key]),
                                                  (f"{weakest[key]:.1f}",reads[key]))):
                        a = x-23+h*45
                        p.box(a-22,y-10,a+22,y+9,"#def1eb" if ok else "#f8ddd0")
                        text(a,y,value,13,GOOD if ok else BAD,not ok,"mm")
    text(28,543,"Left counts wrong assignments out of 2,016. Right shows the lowest open accuracy across worlds and orders.",14,NOTE)
    text(28,573,"Green requires all six orders to pass that check. Orange marks at least one failure. Jitter uses 5, 7 or 9 frames.",14,NOTE)
    return p


def overview(data):
    p = Page()
    text = p.text
    text(28,25,"VM 00312    /    VISUAL KEY ALIGNMENT",14,GOOD,True)
    text(932,25,"29 paired clocks   ·   six orders per clock",15,NOTE,True,"rm")
    text(28,65,"Does retiming the writer’s key help later lookup?",25,INK,True)
    text(28,102,"Both methods use identical familiarity marks. Fresh changes the boards and motion under the same clocks.",15,NOTE)
    xs = (242,329,437,530,635,721,807,897)
    for x,g in ((286,"Seven frames"),(482,"Changed speeds"),(721,"Lowest open %"),(897,"Perfect")):
        text(x,143,g,14,GOOD,True,"mm")
    for x,title in zip(xs,("Passes","Errors","Passes","Errors","A","D","Discs","but fail"),strict=True):
        text(x,170,title,14,NOTE,True,"mm")
    for s,name in enumerate(SUITES):
        for k,method in enumerate(METHODS):
            y = 201+33*(2*s+k)
            if k:
                p.box(23,y-16,937,y+16,PALE)
            text(28,y,name+"  /  "+method,15,INK,k==1)
            values = []
            for part,total in ((slice(0,8),48),(slice(8,None),126)):
                values.extend((f"{data.passed[s,part,:,k].sum()}/{total}",f"{data.errors[s,part,:,k].sum():,}"))
            values.extend(f"{v:.2f}" for v in 100*data.opened[s,:,:,k].min((0,1))/SIZES)
            perfect = data.errors[s,:,:,k].sum(-1)==0
            values.append(str((perfect&~data.identified[s,:,:,k]).sum()))
            for x,v in zip(xs,values,strict=True):
                text(x,y,v,14,INK,k==1,"mm")
    for x in (382,585,851):
        p.box(x,132,x+1,317,P.GRID)
    text(28,344,"Perfect but fail counts orders with no assignment mistakes that miss an open lookup requirement.",14,NOTE)
    text(28,378,"Assignment errors",15,INK,True)
    for x,title in zip((254,364,474,604,738,872),("A","D","Discs","Streak","Dropped","Marks"),strict=True):
        text(x,378,title,14,NOTE,True,"mm")
    for s,name in enumerate(SUITES):
        for k,method in enumerate(METHODS):
            y = 404+24*(2*s+k)
            text(28,y,name+"  /  "+method,14,INK,k==1)
            vals = (*data.errors[s,:,:,k].sum((0,1)),data.longest[s,:,:,k].max(),
                    data.abandoned[s,:,:,k].sum(),data.mark_errors[s].sum())
            for x,v in zip((254,364,474,604,738,872),vals,strict=True):
                text(x,y,f"{v:,}",14,INK,k==1,"mm")
    text(28,505,f"Aligned changes {data.changes[0]:,} development and {data.changes[1]:,} fresh raw slot choices. Dropped counts unconfirmed writes.",14,NOTE)
    text(28,530,"Marks count recognition errors before routing. Streak is the longest consecutive assignment error run.",14,NOTE)
    text(28,553,"A pass needs ≥99% assignments and ≥95% lookup per world with streak ≤2. No predictor weights change.",14,NOTE)
    text(28,576,"Aligned needs 48 original and ≥120 changed passes per set, with at most half the changed errors of Raw.",14,INK,True)
    return p


def scenes(data):
    for s in range(2):
        for i in range(len(CONDITIONS)):
            yield sample(data,s,i),4*FPS if i==CASE else 7
    yield grid(data),10*FPS
    yield overview(data),10*FPS


def render(out):
    data = read(out)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    p = Page(1800)
    for i,page in enumerate((overview(data),sample(data,0,CASE),grid(data))):
        p.image.paste(page.image,(0,1200*i))
        if i:
            p.box(28,600*i,932,600*i+1,P.GRID)
    path = out/"images"/"accuracy.png"
    image = p.image.resize((960,1800),Image.Resampling.LANCZOS)
    for colors in (220,160,116,96,72,48):
        image.quantize(colors,dither=Image.Dither.NONE).save(path,optimize=True)
        if path.stat().st_size<200000:
            break
    else:
        raise ValueError("Oversized chart")
    video = imageio_ffmpeg.write_frames(str(out/"videos"/"route.mp4"),SIZE,fps=FPS,codec="libx264",
                                       quality=None,output_params=["-crf","13","-preset","veryfast","-threads","2"])
    video.send(None)
    try:
        for page,hold in scenes(data):
            frame = page.image.resize(SIZE,Image.Resampling.LANCZOS).tobytes()
            for _ in range(hold):
                video.send(frame)
    finally:
        video.close()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    render(**vars(parser.parse_args()))
