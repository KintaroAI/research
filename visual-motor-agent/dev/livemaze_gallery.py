"""Task 00478. Inspect every decision in the learning life and its matched frozen game."""
import argparse
import json
from pathlib import Path

import numpy as np

from cursor_media import png
from eight_media import WORDS, totals
import mazecursor as maze
from priming_audit import require
from wallpair_media import contact


def events(life):
    """Use raw square sums, with the original fixed-order tie break."""
    a = life["actions"]
    sums = totals(life["policy"])
    np.testing.assert_array_equal(sums.argmax(1), a)
    kinds = [contact(int(c), int(k), int(w), int(g)) for (c, g, w), k in zip(life["before"], a, strict=True)]
    return dict(powers=sums.tolist(), kinds=kinds, actions=a.tolist(), hit=life["hit"].tolist(),
                timeout=life["timeout"].tolist(), cells=life["before"][:, 0].tolist(),
                result=life["actual"][:, 0].tolist())


def segment(life, game, plan):
    """Store one native command strip and three full frames per decision."""
    ix = np.flatnonzero(life["game"] == game)
    require(len(ix) > 0 and np.all(np.diff(ix) == 1), "Missing game")
    np.testing.assert_array_equal(life["step"][ix], np.arange(len(ix)))
    np.testing.assert_array_equal(life["before"][ix[0]], plan["starts"][game])
    frames = []
    for t, i in enumerate(ix):
        a, light = life["actions"][i], plan["lights"][game, t]
        before, after = life["before"][i], life["actual"][i]
        np.testing.assert_array_equal(after, [maze.move(before[0], a, before[2]), *before[1:]])
        frames.extend((life["policy"][i, :16], maze.frame(before, a, light),
                       life["outcome"][i], maze.frame(after, a, light)))
    return dict(start=int(ix[0]), n=len(ix), pixels=png(np.concatenate(frames)))


def payload(lives, plan):
    learned = lives[0]
    a = learned["actions"]
    first = int(np.flatnonzero(lives[1]["actions"] != a)[0])
    streak = int(np.flatnonzero(a != a[-1])[-1]+1)
    last = int(np.flatnonzero(learned["hit"])[-1])
    games = [dict(goal=int(plan["starts"][j, 1]), sides=[segment(life, j, plan) for life in lives])
             for j in range(int(learned["game"][-1])+1)]
    markers = {"Start": 0, "First split": first, "Last hit": last, WORDS[int(a[-1])]+" run begins": streak,
               "Repeated wall": games[403]["sides"][0]["start"], "Final step": len(a)-1}
    return dict(tracks=[events(life) for life in lives], games=games, markers=markers, last=last,
                streak=streak, ids=learned["game"].tolist(), words=WORDS)


def render(out):
    with np.load(out/"mazes.npz", allow_pickle=False) as f:
        plan = dict(f)
    lives = []
    for arm in ("Learn", "Frozen"):
        with np.load(out/f"{arm}.npz", allow_pickle=False) as f:
            lives.append(dict(f))
    data = payload(lives, plan)
    require(len(data["ids"]) == 12000 and data["last"] == 2858 and data["streak"] == 2933,
            "Unexpected learning run")
    page = Path(__file__).with_suffix(".html").read_text()
    require(page.count("__PAYLOAD__") == 1, "Missing payload")
    (out/"comparison.html").write_text(page.replace("__PAYLOAD__", json.dumps(data, separators=(",", ":"))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
