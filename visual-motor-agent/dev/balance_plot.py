"""Show the retention and acquisition measurements for tasks 00264–267."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

from reminder_plot import INK, DIM, BLUE, ACCENT, GRID

GREEN = "#047867"
LABELS = dict(Discs="Food position at +8", A="Original letter shift at +7",
              D="New letter substitution at +7", joint="Both rules correct on disagreements")


def series(arm, start=0, end=None, origin=None, replay=False):
    """Keep original ticks unless plotting time away or A practice only."""
    rows = {}
    for i,t in enumerate(arm["saves"]):
        if t < start or (end is not None and t > end):
            continue
        point = arm["checkpoints"][str(t)]
        values = dict(point["pct"])
        if "D" in values:
            counts = point["pairs"]["disagree"]
            values["joint"] = 100*counts["both"]/counts["total"]
        x = t if origin is None else t-origin
        if replay:
            if i == 7:
                continue  # Never draw the post-visit point as a pre-visit score.
            x = t - max(0,i-1)*1000
            if x != i*40000:
                raise ValueError("Unexpected replay timing")
        rows[x] = values
    if not rows:
        raise ValueError("Missing points")
    return rows


def join(before, after):
    if max(before) != min(after) or before[max(before)] != after[min(after)]:
        raise ValueError("Discontinuous training history")
    return {**before, **after}


def curves(current, read):
    arms = current["arms"]
    if "Standard" in arms:
        return ("Learning a third rule while remembering two worlds", "Ticks learning substitution",
                "Both letter histories end on the same grid. The joint score uses cells that need different answers.",
                [("Ordinary", ACCENT, series(arms["Standard"])),
                 ("Quarter rate", BLUE, series(arms["Reduced"])),
                 ("Fast + slow", GREEN, series(arms["Dual"]))])
    prior = read(247)["arms"]
    live = series(prior["Live"])
    if "Quarter" in arms:
        g240 = read(244)["arms"]["G240"]
        return ("Does slower learning preserve Discs?", "Ticks learning the familiar shift",
                "Ordinary AdamW is shown at its 240k endpoint, just before returning to Discs. All runs used the RTX 4090.",
                [("Ordinary at 240k", ACCENT, series(g240,240000,240000)),
                 ("Quarter rate", BLUE, series(arms["Quarter"])),
                 ("Fast + slow", GREEN, live)])
    if "DualReplay" in arms:
        return ("Adding stored episodes to fast and slow weights", "Letter ticks, excluding replay",
                "Replay scores are measured before each visit. The last point excludes the final replay visit.",
                [("Ordinary + replay", ACCENT, series(read(246)["arms"]["Replay"],replay=True)),
                 ("Fast + slow", BLUE, live),
                 ("Fast + slow + replay", GREEN, series(arms["DualReplay"],replay=True))])
    history = series(read(241)["Run"],960000,1200000,960000)
    main = series(read(248)["arms"]["Main"], origin=-240000)
    return ("One million ticks without Discs", "Letter ticks since the last Discs visit",
            "Ordinary training ran on the RTX 3090. Fast and slow training ran on the RTX 4090. No replay in either run.",
            [("Ordinary", ACCENT, join(history, main)),
             ("Slow alone", BLUE, join(series(prior["Slow"]),series(arms["LongSlow"],origin=-240000))),
             ("Fast + slow", GREEN, join(live,series(arms["Long"],origin=-240000)))])


def plot(data, path):
    title, xlabel, caption, models = data
    third = "D" in next(iter(models[0][2].values()))
    keys = ("D","joint","Discs","A") if third else ("Discs","A")
    fig, axes = plt.subplots(len(keys)//2,2,figsize=(10.2,8 if third else 5.8),dpi=100)
    fig.subplots_adjust(left=.078,right=.974,top=.804 if third else .755,
                        bottom=.27 if third else .34,wspace=.22,hspace=.48)
    fig.text(.036,.93,title,color=INK,weight="bold",fontsize=17)
    total = max(max(s) for _,_,s in models)
    for ax,key in zip(axes.flat,keys,strict=True):
        for j,(name,color,points) in enumerate(models):
            xs,ys=zip(*[(x/1000,y[key]) for x,y in points.items()])
            ax.plot(xs,ys,marker=("s","o","D")[j],ms=5 if len(xs)>1 else 8,
                    color=color,label=name,ls=("-","--","-")[j] if len(xs)>1 else "none",
                    lw=1.9,markeredgecolor="white",markeredgewidth=.5)
        xticks = {96000:[0,24,48,72,96],240000:[0,60,120,180,240],
                  1000000:[0,240,500,750,1000]}[total]
        ax.set_xticks(xticks,labels=["0" if not x else "1M" if x==1000 else f"{x}k" for x in xticks])
        ax.set_xlim(-.025*total/1000,1.035*total/1000)
        lo,hi = (-2,65) if key=="Discs" else (-3,100) if third else (80,94)
        values = [row[key] for _,_,points in models for row in points.values()]
        ax.set_ylim(min(lo, min(values)-1),max(hi, max(values)+1))
        ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
        ax.tick_params(length=0,labelcolor=DIM,pad=6,labelsize=10)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y",color=GRID,lw=.8)
        ax.set_title(LABELS[key],loc="left",color=INK,fontsize=12,weight="bold",pad=10)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="center",ncols=3,
               bbox_to_anchor=(.5,.885 if third else .87),frameon=False,fontsize=11)
    fig.text(.51,.201 if third else .251,xlabel,ha="center",size=10,color=DIM)
    base = .146 if third else .185
    step = .032 if third else .04
    for i,(name,color,points) in enumerate(models):
        y = base-i*step
        fig.text(.038,y,name,weight="bold",color=color,fontsize=10)
        row = points[total]
        txt = "      ".join(f"{label}  {row[k]:.2f}%" for k,label in
                            (("D","Substitution"),("joint","Both"),("Discs","Food"),("A","Shift")) if k in row)
        when = "1M" if total==1000000 else f"{total//1000}k"
        fig.text(.295,y,f"At {when}    "+txt,color=INK,fontsize=10)
    fig.text(.038,.025,caption,fontsize=9.5,color=DIM)
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,metadata={"Software":"KintaroAI Research"})
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    for name,n in (("discs",241),("spacing",244),("replay",246),("consolidate",247),("absence",248)):
        parser.add_argument("--"+name,type=Path,dest=str(n),
                            default=Path.home()/f"data/research/visual-motor-agent/exp_{n:05}")
    paths=vars(parser.parse_args())
    out=paths.pop("out")
    def read(n):
        return json.loads((paths[str(n)]/"summary.json").read_text())
    plot(curves(json.loads((out/"summary.json").read_text()),read),out/"images/accuracy.png")
