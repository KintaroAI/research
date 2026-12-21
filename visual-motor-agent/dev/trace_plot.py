"""Task 00263. Show the uninterrupted absence and separate Discs return branches."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reminder_plot import INK, DIM, GRID, PALE, BLUE, ACCENT


def series(discs, recall, current):
    def food(arm, tick):
        return arm["checkpoints"][str(tick)]["pct"]["Discs"]
    baseline = discs["Run"]
    arms = current["arms"]
    main = arms["Main"]
    history = {t-960000: food(baseline,t) for t in baseline["saves"] if 960000 <= t <= 1200000}
    if history[240000] != food(main,0):
        raise ValueError("The continuation differs from the original run")
    history.update({240000+t: food(main,t) for t in main["saves"]})
    branches = {240000:recall["arms"]["Experienced"],500000:arms["Back500"],
                750000:arms["Back750"],1000000:arms["Back1000"]}
    for t, row in branches.items():
        if history[t] != food(row,0):
            raise ValueError("A return branch does not match the corresponding checkpoint")
    rows = [("1M" if t == 1000000 else f"{t//1000}k", row) for t,row in branches.items()]
    rows.extend([("Letters only",recall["arms"]["Letters"]),("Fresh",recall["arms"]["Fresh"])])
    return (sorted(history.items()), [(t,food(row,2000)) for t,row in branches.items()],
            [(label,[food(row,t) for t in (0,500,1000,2000,6000)]) for label,row in rows])


def plot(discs, recall, current, path):
    history, visits, rows = series(discs, recall, current)
    fig = plt.figure(figsize=(9.6,7.4), dpi=100, facecolor="white")
    def label(x, y, s, size=11, color=INK, bold=False, align="left"):
        fig.text(x,y,s,fontsize=size,color=color,fontweight="bold" if bold else "normal",
                 ha=align, va="center")
    label(.037,.946,"Discs accuracy across one million ticks of letter practice",17,INK,True)
    label(.037,.90,"Food centers within two pixels at +8 on four open recordings. Each return starts from a separate copy.",11,DIM)
    ax=fig.add_axes([.096,.534,.847,.27])
    ax.plot(*zip(*history),color=BLUE,marker="o",ms=4,lw=2,label="Without further Discs practice")
    ax.scatter(*zip(*visits),color=ACCENT,s=48,marker="D",zorder=3,label="After 2,000 Discs ticks on a copy")
    ax.set_xticks([0,240000,500000,750000,1000000],labels=["Start","240k","500k","750k","1M"])
    ax.set_yticks([0,20,40,60],labels=["0%","20%","40%","60%"])
    ax.set_xlim(-5000,1010000)
    ax.set_ylim(-2,max(65,max(y for _,y in history+visits)+4))
    ax.grid(axis="y",color=GRID,linewidth=.85)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both",labelsize=10.5,colors=DIM,length=0,pad=7)
    ax.set_xlabel("Letter ticks since the last Discs visit",fontsize=11,color=DIM,labelpad=7)
    ax.legend(loc="lower center",bbox_to_anchor=(.48,1.01),ncol=2,frameon=False,fontsize=11)
    label(.037,.413,"Accuracy during the return to Discs",14,INK,True)
    xs=(.31,.46,.61,.765,.916)
    label(.043,.362,"Prior absence",11,INK,True)
    for x,s in zip(xs,["Before","500 ticks","1k ticks","2k ticks","6k ticks"]):
        label(x,.362,s,11,ACCENT if x==xs[3] else INK,True,"right")
    for i,(name,values) in enumerate(rows):
        y=.32-.043*i-(.012 if i>=4 else 0)
        if i%2==0:
            fig.add_artist(plt.Rectangle((.03,y-.0215),.91,.043,transform=fig.transFigure,
                                         facecolor=PALE,edgecolor="none",zorder=-1))
        label(.043,y,name,11,INK if i<4 else DIM,i<4)
        for j,(x,v) in enumerate(zip(xs,values)):
            label(x,y,f"{v:.2f}%",11,ACCENT if j==3 else INK,j==3,"right")
    label(.037,.035,"AdamW resets on every return. The last two rows are controls with no prior Discs training of the predictor.",10.3,DIM)
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,metadata={"Software":"KintaroAI Research"})
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    root=Path.home()/"data/research/visual-motor-agent"
    parser.add_argument("--discs",type=Path,default=root/"exp_00241")
    parser.add_argument("--recall",type=Path,default=root/"exp_00242")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    plot(*(json.loads((folder/"summary.json").read_text())
           for folder in (args.discs,args.recall,args.out)), args.out/"images/return.png")
