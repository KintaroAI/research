"""Plot task 00265 first-episode readings on a shared update axis."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

from balance_plot import ACCENT, BLUE, DIM, GREEN, GRID, INK


def plot(rows, output):
    fig, axes = plt.subplots(1,2,figsize=(10.4,5.6),dpi=100)
    fig.subplots_adjust(left=.077,right=.972,top=.73,bottom=.29,wspace=.21)
    fig.text(.038,.915,"How quickly did the predictor switch rules?",color=INK,weight="bold",size=17)
    fig.text(.038,.854,"One 500-tick episode of substitution. Scores are exact letters seven frames ahead on unseen grids.",
             color=DIM,size=11)
    for key,name,ax in zip(("D","A"),("Learning substitution","Retaining the original shift"),axes,strict=True):
        for arm,colour,style,symbol,label in (
                ("Standard",ACCENT,"-","s","Ordinary"),
                ("Reduced",BLUE,"--","o","Quarter rate"),
                ("Dual",GREEN,":","D","Fast + slow")):
            points=rows[arm]
            xs=sorted(map(int,points))
            ys=[100*points[str(t)][key]/points[str(t)]["total"] for t in xs]
            # Use larger square markers under the almost coincident diamond series.
            ax.plot(xs,ys,marker=symbol,ms=6.5 if arm=="Standard" else 4.6,
                    lw=2.1,color=colour,ls=style,markeredgecolor="white",markeredgewidth=.45,label=label)
        ax.set_xlim(-6,480)
        ax.set_ylim(-2,100)
        ax.set_xticks([0,64,128,192,256,384,469])
        ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
        ax.set_title(name,loc="left",fontsize=12,color=INK,weight="bold",pad=10)
        ax.grid(axis="y",color=GRID,lw=.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,labelcolor=DIM,pad=7,labelsize=10)
        ax.set_xlabel("Optimizer updates",color=DIM,labelpad=9)
        if key=="D":
            ax.axhline(70,ls="--",color=DIM,lw=.85)
            ax.text(455,66,"70% threshold",ha="right",va="top",color=DIM,size=9)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="center",ncols=3,bbox_to_anchor=(.5,.117),
               fontsize=11,frameon=False)
    fig.text(.038,.035,"The first update uses 32 ticks. Ordinary and fast + slow predictions nearly coincide. Only markers are measurements.",
             color=DIM,size=10)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,metadata={"Software":"KintaroAI Research"})
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    out=parser.parse_args().out
    plot(json.loads((out/"onset"/"counts.json").read_text()),out/"images"/"onset.png")
