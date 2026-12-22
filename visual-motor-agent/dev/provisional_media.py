"""Task 00293. Contrast one provisional switch under two lengths of bad feedback."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, SIZE, TIE, Page
from folio_media import tile
from persistence_data import DRAWS, PERIOD
from persistence_media import images
from priming_scores import _read
import readme_images as P


ARMS = ("Four","Two","Adaptive","Informed","Provisional","Shuffled")
CASES = ("fresh","long","cross")
FOUR,TWO,PROV = (ARMS.index(k) for k in ("Four","Two","Provisional"))
GOLD = "#efbb42"
NAMES = ("Four","Two","Adaptive","Informed","Provisional","Shuffled")


def load(out):
    data = {}
    for name in CASES:
        with np.load(out/name/"stream.npz") as s, np.load(out/name/"paths.npz") as p:
            row = SimpleNamespace(**{k:s[k] for k in ("index","truth","noise","right","duration")},
                                  route=p["route"],after=p["after"])
        shape = (DRAWS,4*PERIOD)
        if (row.truth.shape != shape or row.route.shape != (DRAWS,len(ARMS),shape[-1])
                or not np.isin(row.route,[0,1]).all() or not np.isin(row.truth,[0,1]).all()
                or not np.array_equal(row.after[:,:,:-1],row.route[:,:,1:])):
            raise ValueError("Unexpected path recording")
        if name != CASES[0]:
            for key in ("index","truth","right","duration"):
                np.testing.assert_array_equal(getattr(row,key),getattr(data[CASES[0]],key))
        data[name] = row
    return data


def costs(data):
    """Positive differences count savings by Provisional on paired draws."""
    result = []
    for name in CASES:
        row = data[name]
        wrong = row.route != row.truth[:,None]
        errors = 16*wrong.sum(2)
        delta = errors[:,TWO]-errors[:,PROV]
        frames = (row.duration[:,None]*wrong).sum(2)
        result.append(SimpleNamespace(mean=errors.mean(0),saving=float(delta.mean()),
                                      time=float((frames[:,TWO]-frames[:,PROV]).mean()),
                                      tally=((delta>0).sum(),(delta==0).sum(),(delta<0).sum())))
    return result


def select(data):
    """Use the first double that triggered an early switch in both versions."""
    a,b = (data[k] for k in ("fresh","long"))
    for n,mask in enumerate(a.noise):
        starts = np.flatnonzero(np.diff(mask.astype(int),prepend=0) == 1)
        for i in starts:
            sl = slice(i,i+8)
            rule = a.truth[n,i]
            if (np.array_equal(a.noise[n,sl],np.arange(8)<2)
                    and np.array_equal(b.noise[n,sl],np.arange(8)<4)
                    and np.all(a.truth[n,sl] == rule)
                    and np.all(a.right[n,i:i+2] == 1-rule)
                    and all((r.route[n,[TWO,PROV],i+2] != rule).all() for r in (a,b))):
                return n,int(i)
    raise ValueError("Cannot illustrate a matched double and quadruple")


def cell(p,x,y,path,expected,temporary=False):
    """Use text as well as color. The gold marker delineates tentative forecasts."""
    if temporary:
        p.box(x-21,y-19,x+21,y+19,GOLD)
    p.box(x-18,y-16,x+18,y+16,(TIE if expected is None else GOOD if path == expected else BAD))
    p.text(x,y,"RN"[path],16,"white",True,"mm")


def example(p,data,n,start):
    text = p.text
    a,b = data["fresh"],data["long"]
    rule = a.truth[n,start]
    text(28,30,"VM 00278    /    FROZEN PREDICTORS",13,GOOD,True)
    text(932,30,f"Illustration   ·   seed {n+DRAWS}   ·   observations {start+1:,}–{start+8:,}",14,NOTE,True,"rm")
    text(28,72,"What if an early switch can be undone?",26,INK,True)
    text(28,113,"After two wins backed by visual cues, try the challenger. Return to the trusted path if the run breaks before four.")
    text(28,149,f"The true rule stays {'RN'[rule]}. Only the length of the misleading burst changes.",16,INK,True)
    for j,title in enumerate(("Observation","Visual cue","Feedback favors","Two predicts","Provisional","Trusted path")):
        text(28,225+43*j,title,15,INK,True)
    for k,(row,title) in enumerate(((a,"2 misleading outcomes"),(b,"4 misleading outcomes"))):
        left = 194+k*381
        text(left+154,191,title,17,INK,True,"mm")
        for j in range(8):
            x,t = left+44*j,start+j
            text(x,225,str(j+1),15,NOTE,True,"mm")
            cell(p,x,268,row.right[n,t],None)
            cell(p,x,311,rule ^ int(row.noise[n,t]),rule)
            for h,policy in enumerate((TWO,PROV,FOUR)):
                path = row.route[n,policy,t]
                cell(p,x,354+43*h,path,rule,policy == PROV and path != row.route[n,FOUR,t])
        cost = 16*(row.route[n,[TWO,PROV],start:start+8] != rule).sum(1)
        text(left+154,488,f"Two   {cost[0]}      Provisional   {cost[1]}",15,INK,True,"mm")
    text(28,488,"Letters missed",15,INK,True)
    p.box(28,515,932,516,P.GRID)
    for j,(color,s) in enumerate(((GOOD,"Matches truth"),(BAD,"Opposes truth"),(GOLD,"Temporary path"),(TIE,"Cue direction"))):
        left = 28+231*j
        p.box(left,539,left+16,555,color)
        text(left+24,547,s,14,NOTE)
    text(28,580,"Two keeps its new choice until challenged again. Only four consecutive wins can change the trusted path.",14,NOTE)


def comparison(p,results,top=0):
    text = p.text
    text(28,top+35,"Mean letter errors across 128 fresh paired draws",24,INK,True)
    text(28,top+73,"Each draw contains 49,152 letters. Short bursts last two or three observations. Long bursts last four or five.")
    text(28,top+114,"Policy",15,NOTE,True)
    scale = 143/max(max(r.mean) for r in results)
    for col,(r,name) in enumerate(zip(results,("Short","Long","Relocated short"),strict=True)):
        left = 170+258*col
        text(left+116,top+114,name,16,INK,True,"mm")
        for j,arm in enumerate(NAMES):
            y = top+151+35*j
            color = GOOD if j == PROV else INK
            if col == 0:
                text(28,y,arm,15,color,True)
            p.box(left,y-8,left+143,y+8,PALE)
            p.box(left,y-8,left+r.mean[j]*scale,y+8,GOOD if j == PROV else TIE)
            text(left+235,y,f"{r.mean[j]:,.1f}",15,color,j == PROV,"rm")
    p.box(28,top+353,932,top+354,P.GRID)
    text(28,top+382,"Provisional against Two",17,INK,True)
    for j,key in enumerate(("Letters saved","Frames saved","Win / tie / loss")):
        y = top+417+31*j
        text(28,y,key,14,NOTE,True)
        for col,r in enumerate(results):
            v = (r.saving,r.time,None)[j]
            label = " / ".join(map(str,r.tally)) if v is None else f"{v:+,.1f}" if v else "0.0"
            color = INK if v is None else GOOD if v>0 else BAD if v<0 else TIE
            text(286+258*col,y,label,15,color,True,"mm")
    text(28,top+519,"Wins compare letter errors. Frames saved count time off the wrong path. Relocated short bursts can span rule changes.",14,NOTE)
    text(28,top+546,"Adaptive uses recent evidence to allow fast switches. Informed knows when rules change frequently.",14,NOTE)
    text(28,top+573,"Shuffled uses the provisional policy with cue timing scrambled. Four waits for four wins on every switch.",14,NOTE)


def chart(path,data,n,start,results):
    p = Page(1200)
    example(p,data,n,start)
    p.box(28,602,932,603,P.GRID)
    comparison(p,results,602)
    p.image.resize((960,1200),Image.Resampling.LANCZOS).quantize(224,dither=Image.Dither.NONE).save(path,optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError("Oversized chart")


def event(data,views,n,start,offset,reveal):
    """Two timelines see the same forecasts and cues. Only the feedback differs."""
    p = Page()
    text = p.text
    i = start+offset
    short,long = data["fresh"],data["long"]
    elapsed = int(short.duration[n,:i+int(reveal)].sum())
    text(28,30,f"VM 00278    /    SEED {n+DRAWS}    /    OBSERVATION {i+1:,}",13,GOOD,True)
    text(932,30,f"Frame {elapsed:,}   ·   Step {offset+1} of 5",15,NOTE,True,"rm")
    text(28,73,"Same forecasts and cues, different feedback",25,INK,True)
    text(28,112,"The visual cue favors "+"RN"[short.right[n,i]]+". Each path predicts 16 letters seven frames ahead.")
    idx = short.index[n,i]
    t = short.truth[n,i]
    f = [int(r.noise[n,i]) ^ t for r in (short,long)]
    pages,targets = views
    labels = ("R forecast","N forecast","Short feedback","Long feedback","True answer")
    for j,title in enumerate(labels):
        x = 112+184*j
        text(x,150,title,16,INK,True,"mm")
        if j < 2 or reveal:
            page = pages[j,idx] if j < 2 else targets[(*f,t)[j-2],idx]
            p.image.paste(tile(page,256),(2*x-128,344))
        else:
            p.box(x-64,172,x+64,300,PALE)
            text(x,236,"?",35,NOTE,True,"mm")
    for j,title in enumerate(("Burst length","Trusted now","Forecast used","Next forecast","Letters missed")):
        text(112+184*j,337,title,15,NOTE,True,"mm")
    for j,row in enumerate((short,long)):
        y = 377+47*j
        trusted,chosen = row.route[n,[FOUR,PROV],i]
        next_choice = row.after[n,PROV,i]
        past = slice(start,i+int(reveal))
        missed = 16*int((row.route[n,PROV,past] != row.truth[n,past]).sum())
        p.box(28,y-20,932,y+20,PALE)
        values = (("Short","Long")[j],"RN"[trusted],"RN"[chosen],"RN"[next_choice] if reveal else "?",str(missed))
        for k,value in enumerate(values):
            x = 112+184*k
            if k==2 and chosen != trusted:
                p.box(x-23,y-16,x+23,y+16,GOLD)
            text(x,y,value,17,INK,True,"mm")
    if not reveal:
        msg = "Both choices are locked in. Gold marks a provisional forecast."
    elif offset == 0:
        msg = "Both feedback pages match the challenger. One win is too early to switch."
    elif offset == 1:
        msg = "Two cue-backed wins. Both controllers will try the challenger on the next forecast."
    elif offset == 2:
        msg = "The short burst has ended. Only that controller can switch back on the next forecast."
    elif offset == 3:
        msg = "The longer burst has now given the challenger four wins. The trusted path changes."
    else:
        msg = "Both now see correct feedback. The longer burst has changed which path is trusted."
    text(28,493,msg,17,INK,True)
    text(28,547,"Both runs use Provisional. Each controller sees its own feedback after committing to a forecast.",15,NOTE)
    text(28,573,"Only the viewer sees the true answer and burst length. Errors count all letters missed since step one.",15,NOTE)
    return p


def scenes(data,views,n,start,results):
    for i in range(5):
        yield event(data,views,n,start,i,False),3*FPS if i==0 else FPS
        yield event(data,views,n,start,i,True),3*FPS
    p = Page()
    example(p,data,n,start)
    yield p,10*FPS
    p = Page()
    comparison(p,results)
    yield p,12*FPS


def render(out,reference):
    data = load(out)
    results = costs(data)
    n,start = select(data)
    views = images(reference)
    ids = data["fresh"].index[n,start:start+5]
    for j in (0,1):
        np.testing.assert_array_equal(_read(views[0][j,ids]),_read(views[1][j,ids]))
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    chart(out/"images"/"accuracy.png",data,n,start,results)
    video = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"),SIZE,fps=FPS,codec="libx264",
                                       quality=None,output_params=["-crf","13","-preset","veryfast","-threads","2"])
    video.send(None)
    try:
        for page,hold in scenes(data,views,n,start,results):
            frame = page.image.resize(SIZE,Image.Resampling.LANCZOS).tobytes()
            for _ in range(hold):
                video.send(frame)
    finally:
        video.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out","reference"):
        parser.add_argument("--"+key,type=Path,required=True)
    render(**vars(parser.parse_args()))
