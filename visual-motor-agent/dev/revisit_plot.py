"""Checkpoint plots for tasks 00268 through 00271."""
import argparse
import json
from pathlib import Path

import numpy as np

import balance_plot as B
from balance_plot import ACCENT, BLUE, DIM, GREEN, GRID, INK, plt, PercentFormatter


def before_visits(row, first):
    """Plot at elapsed letter ticks, omitting any score immediately after a visit."""
    t = row["saves"]
    if t[0]!=0 or t[-1]!=41000*(len(t)-2):
        raise ValueError("Invalid visit boundaries")
    values = B.series(row)
    result = {0:values[0]} if first==1 else {}
    for j,time in enumerate(t[1:-1]):
        if time!=(j+1)*41000-1000:
            raise ValueError("Expected a pre-visit checkpoint")
        result[40000*(first+j)] = values[time]
    return result


def curves(current,read):
    arms=current["arms"]
    if "Practice" in arms:
        return ("Replaying shifts while learning substitution", "Ticks learning substitution",
                "Each method uses one shift reminder per 16 substitution updates. Joint accuracy counts disagreements only.",
                [("Ordinary",ACCENT,B.series(arms["Practice"])),
                 ("Quarter rate",BLUE,B.series(arms["Gentle"])),
                 ("Fast + slow",GREEN,B.series(arms["Split"]))])
    early = read("dual_replay")["arms"]["DualReplay"]
    replay = before_visits(early,1)
    if "SmallReplay" in arms:
        return ("Three ways to learn from the same stored episodes", "Letter ticks, excluding replay",
                "Scores after the start are taken immediately before each replay visit. Every visit uses 1,000 stored Discs frames.",
                [("Ordinary",ACCENT,before_visits(read("replay")["arms"]["Replay"],1)),
                 ("Quarter rate",BLUE,before_visits(arms["SmallReplay"],1)),
                 ("Fast + slow",GREEN,replay)])
    replay.update(before_visits(arms["Visits"],7))
    slow = B.series(arms["VisitSlow"])
    if sorted(slow)!=[0,163000,368000,573000,778000,779000]:
        raise ValueError("Wrong slow-only checkpoints")
    slow_pre = {j*40000:slow[(j-6)*41000-1000] for j in (10,15,20,25)}
    no_replay = B.join(B.series(read("consolidate")["arms"]["Live"]),
                       B.series(read("long")["arms"]["Long"],origin=-240000))
    return ("One million letter ticks with stored Discs reminders", "Letter ticks, excluding replay",
            "All use fast and slow weights. Replay points precede each visit. Slow alone uses the same run without its fast residual.",
            [("No replay",ACCENT,no_replay),("Replay · slow alone",BLUE,slow_pre),("Replay · combined",GREEN,replay)])


def adaptive(arms,read,out,path):
    fixed = [read("third")["arms"]["Dual"],read("consolidate")["arms"]["Live"]]
    fig,axes = plt.subplots(2,2,figsize=(10.4,7.2),dpi=100)
    fig.subplots_adjust(left=.075,right=.97,top=.78,bottom=.165,wspace=.21,hspace=.59)
    fig.text(.035,.93,"Changing slow transfer in response to prediction error",size=17,color=INK,weight="bold")
    fig.text(.035,.879,"Each column starts from the same predictor. No replay. The lower panels show the first 469 updates.",
             size=10.5,color=DIM)
    for j,(name,title) in enumerate((("SurpriseD","New substitution"),("SurpriseA","Familiar shift"))):
        row = arms[name]
        top,gate = axes[:,j]
        for label,src,color,marker in (("Fixed",fixed[j],BLUE,"o"),("Adaptive",row,GREEN,"D")):
            values=B.series(src)
            x,y=zip(*[(t/1000,r["Discs"]) for t,r in values.items()])
            top.plot(x,y,label=label,color=color,marker=marker,ls="--" if label=="Fixed" else "-",ms=5)
        top.set_title(title+" · food accuracy at +8",loc="left",fontsize=12,weight="bold",color=INK,pad=9)
        top.set_ylim(-2,67)
        top.set_xticks(np.linspace(0,x[-1],5),labels=["0"]+[f"{i}k" for i in ([24,48,72,96] if j==0 else [60,120,180,240])])
        top.set_xlabel("Ticks of letter practice",color=DIM,labelpad=6)
        top.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
        top.legend(loc="lower left",frameon=False,ncol=2,fontsize=10)
        with np.load(out/name/"training.npz",allow_pickle=False) as f:
            multiplier=f["gate"][:469,2]
        gate.axhline(1.,ls="--",color=BLUE,lw=1.8)
        gate.plot(range(1,470),multiplier,color=GREEN,lw=1.8)
        gate.set_title("Slow transfer multiplier",loc="left",fontsize=12,weight="bold",color=INK,pad=8)
        gate.set_xlabel("Optimizer updates",color=DIM,labelpad=6)
        gate.set_xticks([1,100,200,300,400,469])
        gate.set_ylim(0,4.1)
        gate.set_yticks([.25,1,2,3,4],labels=["0.25×","1×","2×","3×","4×"])
        for ax in (top,gate):
            ax.grid(axis="y",color=GRID,lw=.8)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0,labelcolor=DIM,pad=6,labelsize=10)
    fig.text(.036,.038,"The adaptive multiplier ranges from 0.25× to 4×. The fixed model uses 1×. The decay of the fast residual stays the same.",
             size=10,color=DIM)
    fig.savefig(path,metadata={"Software":"KintaroAI Research"})
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("out","discs","replay","consolidate","quarter","third","dual-replay","long"):
        parser.add_argument("--"+key,type=Path,required=True)
    options=vars(parser.parse_args())
    def read(k):
        return json.loads((options[k]/"summary.json").read_text())
    out=options["out"]
    path=out/"images"/"accuracy.png"
    path.parent.mkdir(parents=True,exist_ok=True)
    current=read("out")
    if "SurpriseD" in current["arms"]:
        adaptive(current["arms"],read,out,path)
    else:
        B.plot(curves(current,read),path)
