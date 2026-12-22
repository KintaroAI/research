"""Task 00292. A clock in rendered frames, real decisions and paired costs."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, SIZE, Page
from folio_media import tile
import loop_data
from persistence_data import DRAWS, PERIOD, ROWS
from priming_scores import _read
import readme_images as P


ARMS = ("Four", "Two", "Three", "One", "Plain2", "Plain3", "Adaptive", "Shuffled", "Informed")
ADAPT = ARMS.index("Adaptive")
COLORS = ("#3843a3", "#bf598f")
SLOW, FAST = "#577593", "#d38d36"


def read(out):
    with np.load(out/"stream.npz") as s, np.load(out/"paths.npz") as p:
        data = SimpleNamespace(**{k:s[k] for k in ("index","truth","rapid","noise","right","duration")},
                               **{k:p[k] for k in ("route","count","short")})
    for k,v in vars(data).items():
        shape = (DRAWS,len(ARMS),4*PERIOD) if k in ("route","count","short") else (DRAWS,4*PERIOD)
        if v.shape != shape or not np.isfinite(v).all():
            raise ValueError(f"Invalid {k} recording")
    if (not np.isin(data.route,[0,1]).all() or not np.isin(data.truth,[0,1]).all()
            or not (data.duration > 0).all() or not ((data.index >= 0) & (data.index < ROWS)).all()):
        raise ValueError("Bad path, clock or forecast index")
    return data


def costs(d):
    """The two candidates were checked for exactly complementary hits in persistence_data."""
    wrong = d.route != d.truth[:,None]
    rapid = d.rapid[:,None].astype(bool)
    loss = 16*wrong.sum(2)
    return SimpleNamespace(errors=loss, slow=16*(wrong & ~rapid).sum(2).mean(0),
                           fast=16*(wrong & rapid).sum(2).mean(0),
                           time=(wrong*d.duration[:,None]).sum(2).mean(0),
                           beaten=(loss > loss[:,ADAPT,None]).sum(0))


def choose(d):
    """Pick one illustrative draw. The aggregate always uses all draws."""
    for n,t in enumerate(d.truth):
        actual = np.flatnonzero(np.diff(t,prepend=1))
        burst = np.flatnonzero(np.diff(d.noise[n].astype(int),prepend=0) == 1)
        found = []
        for real,idx in ((False,burst),(True,actual)):
            # Compare cases where two cue-backed wins would change the forecast.
            selected = d.route[n,:,idx+2]
            earlier = d.route[n,ADAPT,idx]
            early = selected[:,1] != earlier
            available = d.short[n,ADAPT,idx].astype(bool)
            ok = (early & (available == real) & (d.rapid[n,idx] == real)
                  & (selected[:,ADAPT] == t[idx]) & (selected[:,0] == earlier))
            if ok.any():
                found.append(int(idx[ok][0]))
        if len(found) == 2:
            return n,found
    raise ValueError("Missing contrasting examples")


def stripes(p,x,values,top,bottom,palette):
    """Merge consecutive equal values so runs keep their actual widths."""
    edges = np.r_[0,np.flatnonzero(values[1:] != values[:-1])+1,len(values)]
    for a,b in zip(edges[:-1],edges[1:],strict=True):
        p.box(x[a],top,x[b],bottom,palette[int(values[a])])


def clock(d,n):
    frames = np.r_[0,np.cumsum(d.duration[n])]
    return frames,169+763*frames/frames[-1]


def timeline(p,d,n):
    text = p.text
    frames,x = clock(d,n)
    text(28,30,"VM 00277    /    FROZEN PREDICTORS",13,GOOD,True)
    text(932,30,f"Illustrative draw   ·   seed {n}",15,NOTE,True,"rm")
    text(28,74,"Can the controller learn when to switch early?",26,INK,True)
    text(28,114,"The rule changes twice or 24 times per period. Each period has 24 bursts of misleading feedback.")
    for j in range(4):
        a,b = PERIOD*j,PERIOD*(j+1)
        fast = d.rapid[n,a]
        p.box(x[a],145,x[b]-1,178,FAST if fast else SLOW)
        text((x[a]+x[b])/2,161,"24 changes" if fast else "2 changes",15,INK if fast else "#ffffff",True,"mm")
        if j:
            p.box(x[a],178,x[a]+1,436,P.GRID)
    for name,y in (("Hidden pace",161),("True rule",205),("Active path",239),("Bad feedback",275),
                   ("Past successes",338),("Shortcut on",420)):
        text(28,y,name,14,INK,True)
    stripes(p,x,d.truth[n],194,216,COLORS)
    stripes(p,x,d.route[n,ADAPT],228,250,COLORS)
    stripes(p,x,d.noise[n],267,283,(PALE,BAD))
    stripes(p,x,d.short[n,ADAPT],410,430,(PALE,GOOD))
    count = d.count[n,ADAPT]
    # Each value describes the instant before the observation's feedback.
    for h in (8,3,0):
        y = 391-11*h
        text(158,y,str(h),12,GOOD if h == 3 else NOTE,False,"rm")
        p.box(x[0],y,x[-1],y+1,GOOD if h == 3 else P.GRID)
    edges = np.r_[0,np.flatnonzero(count[1:] != count[:-1])+1,len(count)]
    points = [(round(2*x[i]),2*(391-11*int(count[a]))) for a,b in zip(edges[:-1],edges[1:],strict=True)
              for i in (a,b)]
    p.draw.line(points,INK,4)
    text(28,455,"Elapsed frames",14,NOTE)
    for k in range(0,4*PERIOD+1,PERIOD):
        text(x[k],455,f"{frames[k]:,}",13,NOTE,False,"rm" if k == 4*PERIOD else "mm")
    for k,ch in enumerate("RN"):
        x0 = 28+60*k
        p.box(x0,302,x0+14,316,COLORS[k])
        text(x0+20,309,ch,14,COLORS[k],True)
    p.box(28,485,932,581,PALE)
    text(46,512,"An attempt succeeds when two challenger wins turn into four in a row.",17,INK,True)
    text(46,541,"With at least three successes in the last eight attempts, two wins backed by visual cues can switch paths.",14,NOTE)
    text(46,565,"Otherwise the controller waits for four wins. It never sees the pace labels or the true rule.",14,NOTE)


def comparison(p,c,top=0):
    text = p.text
    text(28,top+38,"Mean cost across all 128 paired draws",24,INK,True)
    text(28,top+75,"Each draw scores 49,152 letters. Bar lengths count errors in the two types of period.")
    for i,(name,color) in enumerate((("2 changes",SLOW),("24 changes",FAST))):
        x = 171+i*145
        p.box(x,104+top,x+16,119+top,color)
        text(x+24,top+111,name,14,NOTE)
    for title,x in (("Policy",28),("Missed letters",627),("Frames wrong",780),("Adaptive wins",931)):
        text(x,top+111,title,14,NOTE,True,"lm" if x == 28 else "rm")
    order = (0,1,2,3,4,5,6,7,8)
    names = ("Four","Two + cues","Three + cues","One","Plain two","Plain three","Adaptive","Shuffled cues","Informed")
    means = c.errors.mean(0)
    width = 315/max(1,means.max())
    for j,k in enumerate(order):
        y = top+151+37*j
        if k == ADAPT:
            p.box(21,y-17,937,y+17,"#dcf2ed")
        elif j%2 == 0:
            p.box(21,y-17,937,y+17,PALE)
        text(28,y,names[k],15,GOOD if k == ADAPT else INK,True)
        a,b = 172+width*c.slow[k],172+width*means[k]
        p.box(172,y-8,a,y+8,SLOW)
        p.box(a,y-8,b,y+8,FAST)
        for value,x in ((f"{means[k]:,.1f}",627),(f"{c.time[k]:,.0f}",780),
                        ("—" if k == ADAPT else f"{c.beaten[k]}/128",931)):
            text(x,y,value,15,GOOD if k == ADAPT else INK,k == ADAPT,"rm")
    text(28,top+493,"Adaptive wins count draws where it missed fewer letters than the policy in that row.",15,INK,True)
    text(28,top+527,"Shuffling breaks cue timing. Informed sees the pace and uses Two with cues in rapid periods, Four otherwise.",14,NOTE)
    text(28,top+556,"One, Plain two, Plain three and Four use consecutive wins alone. Frames wrong includes recovery after false alarms.",14,NOTE)


def chart(d,n,c,path):
    p = Page(1180)
    timeline(p,d,n)
    p.box(28,593,932,594,P.GRID)
    comparison(p,c,593)
    p.image.resize((960,1180),Image.Resampling.LANCZOS).quantize(224,dither=Image.Dither.NONE).save(path,optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError("Oversized PNG")


def images(reference):
    """Fetch the two saved candidates and render the original targets independently."""
    pages,targets = [],[]
    for key,name in zip("RN",("frozen","spare_Four_63000"),strict=True):
        with np.load(reference/"pages"/(name+".npz")) as saved:
            pages.append(saved[key])
        targets.append(np.concatenate([f[:,6] for _,f in loop_data.test(key)]))
    return np.stack(pages),np.stack(targets)


def event(d,n,views,start,offset,reveal):
    """Selected path and current cue are visible before the two outcome panels open."""
    p = Page()
    text = p.text
    i = start+offset
    frames,_ = clock(d,n)
    short = d.short[n,ADAPT,i]
    actual = int(d.truth[n,i])
    feedback = actual ^ int(d.noise[n,i])
    path = d.route[n,ADAPT,i]
    after = d.route[n,ADAPT,i+1]
    text(28,30,f"VM 00277    /    SEED {n}    /    OBSERVATION {i+1}",13,GOOD,True)
    text(932,30,f"Frame {frames[i+int(reveal)]:,}   ·   Step {offset+1} of 3",15,NOTE,True,"rm")
    text(28,74,"The shortcut is "+("available" if short else "blocked"),26,INK,True)
    text(28,116,f"Past successes    {d.count[n,ADAPT,i]}     /     Required    3",16,NOTE,True)
    text(931,116,"Current visual cue favors "+"RN"[d.right[n,i]],16,NOTE,True,"rm")
    pages,targets = views
    idx = d.index[n,i]
    for j,title in enumerate(("R forecast","N forecast","Feedback","True answer")):
        x = 137+229*j
        text(x,166,title,18,INK,True,"mm")
        if j == path:
            p.box(x-79,182,x+79,340,COLORS[j])
        if j < 2 or reveal:
            frame = pages[j,idx] if j < 2 else targets[feedback if j == 2 else actual,idx]
            p.image.paste(tile(frame,288),(2*x-144,378))
        else:
            p.box(x-72,189,x+72,333,PALE)
            text(x,261,"?",37,NOTE,True,"mm")
        if j < 2:
            text(x,362,"Selected" if j == path else "Alternative",16,COLORS[j],j == path,"mm")
        elif reveal:
            if j == 2:
                text(x,362,"Matches "+"RN"[feedback],16,NOTE,True,"mm")
            else:
                text(x,362,"Rule "+"RN"[actual],16,NOTE,True,"mm")
    p.box(28,397,932,515,PALE)
    if not reveal:
        text(48,431,"The controller has committed to path "+"RN"[path]+".",19,INK,True)
        text(48,477,"It will compare the two forecasts once feedback arrives.",17,NOTE)
    else:
        score = 16 if path == actual else 0
        text(48,431,f"Correct letters    {score} / 16",18,GOOD if score else BAD,True)
        text(909,431,"Misleading feedback" if d.noise[n,i] else "Accurate feedback",17,NOTE,True,"rm")
        if offset == 0:
            caption = "Path "+"RN"[feedback]+" wins this comparison. One win is too early to switch."
        elif offset == 1:
            caption = ("Two wins and two supporting cues. Adaptive " +
                       ("switches to " if path != after else "stays on ")+"RN"[after]+" for the next forecast.")
        else:
            name = "Four" if short else "Two with cues"
            other = d.route[n,0 if short else 1,i]
            caption = f"Adaptive now uses {'RN'[path]}. {name} uses {'RN'[other]} and misses all 16 letters."
        text(48,477,caption,17,INK)
    text(28,559,"Both paths predict seven frames ahead. Only the viewer sees the true answer during a misleading burst.",15,NOTE)
    return p


def scenes(d,n,starts,c,views):
    base = Page()
    timeline(base,d,n)
    frames,x = clock(d,n)
    # Reveal both the trace and controller history on one common clock.
    for t in range(1,10*FPS):
        elapsed = frames[-1]*t//(10*FPS)
        pos = 169+763*elapsed/frames[-1]
        p = Page()
        p.image.paste(base.image)
        p.box(pos,181,x[-1]+2,436,P.SURFACE)
        p.box(pos-2,181,pos,436,INK)
        p.box(480,11,935,48,P.SURFACE)
        p.text(932,30,f"Seed {n}   ·   Frame {elapsed:,}",15,NOTE,True,"rm")
        yield p,1
    yield base,4*FPS+1
    for start in starts:
        for j in range(3):
            yield event(d,n,views,start,j,False),16 if j == 0 else 10
            yield event(d,n,views,start,j,True),42 if j == 2 else 32
    result = Page()
    comparison(result,c)
    yield result,10*FPS


def render(out,reference):
    d = read(out)
    c = costs(d)
    n,starts = choose(d)
    views = images(reference)
    ids = d.index[n,np.r_[starts[0]:starts[0]+3,starts[1]:starts[1]+3]]
    for j in (0,1):
        np.testing.assert_array_equal(_read(views[0][j,ids]),_read(views[1][j,ids]))
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    chart(d,n,c,out/"images"/"accuracy.png")
    video = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"),SIZE,fps=FPS,codec="libx264",
                                       quality=None,output_params=["-crf","13","-preset","veryfast","-threads","2"])
    video.send(None)
    try:
        for p,hold in scenes(d,n,starts,c,views):
            frame = p.image.resize(SIZE,Image.Resampling.LANCZOS).tobytes()
            for _ in range(hold):
                video.send(frame)
    finally:
        video.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out","reference"):
        parser.add_argument("--"+key,type=Path,required=True)
    render(**vars(parser.parse_args()))
