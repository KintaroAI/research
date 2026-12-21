"""Tasks 00268–271. Revisit the same open examples under replay and adaptive transfer."""
import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np

import balance_media as B
import recall_media as R
from trace_media import REBUILT, views


PRACTICE = ("Practice", "Gentle", "Split")
SMALL = ("SmallReplay",)
SURPRISE = ("SurpriseD", "SurpriseA")
STORED = ("Visits", "VisitSlow")
NOVEL = ("Practice", "Gentle", "Split", "SurpriseD", *B.THIRD)
PRE = {j: (j-6)*41000-1000 for j in range(7, 26)}
CONTINUE = [0, *PRE.values(), 779000]
SLOW = [0, *(PRE[j] for j in (10, 15, 20, 25)), 779000]


def schedule(out, discs, replay, consolidate, quarter, third, dual_replay, long):
    groups = [arms for arms in (PRACTICE, SMALL, SURPRISE, STORED)
              if any((out/arm/"info.json").exists() for arm in arms)]
    if len(groups) != 1:
        raise ValueError("Expected one revisit experiment")
    arms = groups[0]
    if arms == PRACTICE:
        plan = {a: (out/a, B.NEW) for a in arms}
        plan.update({a: (third/a, B.NEW) for a in B.THIRD})
    elif arms == SMALL:
        plan = {"SmallReplay": (out/"SmallReplay", B.VISITS), "Replay": (replay/"Replay", B.VISITS),
                "DualReplay": (dual_replay/"DualReplay", B.VISITS), "Quarter": (quarter/"Quarter", B.GAP)}
    elif arms == SURPRISE:
        plan = {"SurpriseD": (out/"SurpriseD", B.NEW), "Dual": (third/"Dual", B.NEW),
                "Reduced": (third/"Reduced", B.NEW), "SurpriseA": (out/"SurpriseA", B.GAP),
                "Live": (consolidate/"Live", B.GAP)}
    else:
        plan = {"Visits": (out/"Visits", CONTINUE), "VisitSlow": (out/"VisitSlow", SLOW),
                "DualReplay": (dual_replay/"DualReplay", B.VISITS), "Long": (long/"Long", B.EXTENSION),
                "Fork": (discs/"Run", [960000])}
    for arm, (folder, ticks) in plan.items():
        info = json.loads((folder/"info.json").read_text())
        if set(info["tests"]) != ({"A", "D", "Discs"} if arm in NOVEL else {"A", "Discs"}):
            raise ValueError(f"Wrong worlds for {arm}")
        if not (ticks[0] in info["saves"] if arm == "Fork" else ticks == info["saves"]):
            raise ValueError(f"Wrong checkpoints for {arm}")
    return arms, plan


def trial(arms):
    if arms == PRACTICE:
        stages = [R.Stage("No replay · 96k D ticks", [(a, 96000) for a in B.THIRD], list(B.THIRD))]
        stages.extend(R.Stage(f"A replay · {t//1000}k D ticks", [(a, t) for a in arms], list(arms))
                      for t in (48000, 72000, 96000))
        return R.Trial("Can replay preserve three skills?",
                       "A shifts letters. D replaces them. Replay adds one old A window per 16 D updates. No Discs are replayed.",
                       "Standard and Practice use AdamW. Reduced and Gentle use a quarter rate. Dual and Split use fast and slow weights.",
                       stages)
    if arms == SMALL:
        stages = [R.Stage(name, [("Quarter", 240000), ("Replay", t), ("SmallReplay", t), ("DualReplay", t), REBUILT],
                          ["Quarter", "Replay", "SmallReplay", "DualReplay", "Rebuilt"])
                  for t, name in ((245000, "Before replay 6"), (246000, "After replay 6"))]
        return R.Trial("Replay at a smaller learning rate",
                       "All runs have 240k A ticks. Quarter skips replay. Each other run replays 1k old Discs ticks per 40k A.",
                       "Quarter and SmallReplay use a quarter rate. Replay uses ordinary AdamW. DualReplay adds fast and slow weights.",
                       stages)
    if arms == SURPRISE:
        stages = [R.Stage(f"After {t:,} D ticks", [(a, t) for a in ("Reduced", "Dual", "SurpriseD")],
                          ["Reduced", "Dual", "SurpriseD"]) for t in (500, 12000, 96000)]
        return R.Trial("Adapting to a new letter rule",
                       "Train on D alone. A moves letters right. D replaces them in place. Discs tests motion.",
                       "Reduced uses quarter-rate AdamW. Dual has fixed slow transfer. SurpriseD adjusts it with sustained error.", stages)
    stages = [R.Stage(name, [("Long", 760000), ("Visits", t), ("VisitSlow", t)], ["Long", "Visits", "Slow only"])
              for t, name in ((778000, "Before visit 25"), (779000, "After visit 25"))]
    return R.Trial("One million ticks of letter shifts",
                   "Each model has one million A ticks. Visits replays 1k old Discs ticks after each 40k A. Long skips replay.",
                   "Both use fast and slow weights. Slow only reads Visits without its fast residual. Long stays fixed for comparison.",
                   stages)


def checkpoint(key):
    arm, tick = key
    if arm in NOVEL:
        return f"{arm} · {tick:,} D ticks"
    if arm in STORED:
        title = "Visits" if arm == "Visits" else "Slow only"
        if tick in (0, 779000):
            when = "after visit 6" if not tick else "after visit 25"
        else:
            when = f"before visit {6+(tick+1000)//41000}"
        return f"{title} · {when}"
    if arm == "SmallReplay":
        return B.checkpoint(("Replay", tick)).replace("Replay", "SmallReplay", 1)
    return B.checkpoint(key)


def load(arms, plan):
    if arms != SURPRISE:
        return B.load(B.THIRD if arms == PRACTICE else B.RATE, plan), None
    novel = B.load(B.THIRD, {a: p for a, p in plan.items() if a in NOVEL})
    familiar = B.load(B.RATE, {"SurpriseA": plan["SurpriseA"]})
    control = B.load(B.RATE, {"Live": plan["Live"]})
    # Live was evaluated on the 4090. Keep the 3090 reconstruction as the displayed control.
    for group, reference in zip(familiar, control, strict=True):
        for sample, old in zip(group, reference, strict=True):
            np.testing.assert_array_equal(sample.history, old.history)
            np.testing.assert_array_equal(sample.actual.pixels, old.actual.pixels)
            sample.forecasts.update(old.forecasts)
    return novel, familiar


def payload(spec, examples, focus):
    keys = list(examples[0][0].forecasts)
    return dict(description=spec.description, detail=spec.detail,
                keys=keys, names=[checkpoint(key) for key in keys], focus=[keys.index(k) for k in focus],
                examples=[[B.C.payload(s, keys) for s in group] for group in examples],
                letters=[B.symbol(i, True) for i in range(B.BLANK+1)])


def gallery(arms, spec, examples, familiar, path):
    focus = {PRACTICE: [("Dual", 96000), ("Split", 96000)],
             SMALL: [("SmallReplay", 245000), ("DualReplay", 245000)],
             SURPRISE: [("Dual", 96000), ("SurpriseD", 96000)],
             STORED: [("Long", 760000), ("Visits", 778000)]}[arms]
    data = payload(spec, examples, focus)
    html = B.third_gallery_template() if arms in (PRACTICE, SURPRISE) else R.HTML
    # The earlier gallery expands G240-style gap names. Gentle is an optimizer arm.
    html = html.replace("arm.startsWith('G')", "/^G[0-9]+$/.test(arm)")
    if arms == SURPRISE:
        alt = R.Trial("Practicing the familiar shift",
                      "Live uses fixed slow transfer. SurpriseA adjusts it with sustained error. Both train on A alone.",
                      "Live used a 4090. SurpriseA and the displayed reconstruction used a 3090.", [])
        data["familiar"] = payload(alt, familiar, [("Live", 240000), ("SurpriseA", 240000)])
        html = dual_template(html, alt.title)
    html = html.replace("HEADLINE", spec.title).replace("PAYLOAD", json.dumps(data, separators=(",", ":")))
    path.write_text(html, encoding="utf-8")


def dual_template(html, alt_title):
    """Switch both the data and reader between three-world and two-world comparisons."""
    intro, marker, rest = html.partition("function draw(){")
    novel, tail, controls = rest.partition("for(const id of ['rec','obs'")
    familiar = R.HTML.split(marker)[1].split(tail)[0]
    chooser = """<nav><button id="novel">Train on D</button><button id="known">Train on A</button></nav>"""
    intro = intro.replace("<h1>HEADLINE</h1>", chooser+"<h1>HEADLINE</h1>")
    intro = intro.replace("d=JSON.parse($('data').textContent)",
                          "data=JSON.parse($('data').textContent),known=location.hash==='#familiar',d=known?data.familiar:data")
    intro += """
for(const [id,hash] of [['novel','#novel'],['known','#familiar']]){
 $(id).setAttribute('aria-pressed',known===(id==='known'))
 $(id).onclick=()=>{location.hash=hash}
}
window.addEventListener('hashchange',()=>location.reload())
if(known)document.querySelector('h1').textContent=document.title='"""+alt_title+"'\n"
    return (intro+"function draw(){if(known)return drawFamiliar()\n"+novel+
            "function drawFamiliar(){"+familiar+tail+controls)


def render(out, discs, replay, consolidate, quarter, third, dual_replay, long):
    arms, plan = schedule(out, discs, replay, consolidate, quarter, third, dual_replay, long)
    spec = trial(arms)
    examples, familiar = load(arms, plan)
    (out/"videos").mkdir(exist_ok=True)
    (out/"images").mkdir(exist_ok=True)
    gallery(arms, spec, examples, familiar, out/"comparison.html")
    if arms == SMALL:
        examples = views(examples)
    if arms in (PRACTICE, SURPRISE):
        size, frame, still = B.TRIPLE_SIZE, B.third_frame, B.third_still
    else:
        size, frame, still = R.SIZE, R.frame, R.still
    still(spec, examples, out/"images"/"forecast.png")
    movie = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"), size, fps=12, codec="libx264",
                                        quality=None, output_params=["-crf", "10", "-threads", "2"])
    movie.send(None)
    try:
        for group in examples:
            for stage, h, repeats in R.sequence(spec):
                rgb = frame(spec, group, stage, h).tobytes()
                for _ in range(repeats):
                    movie.send(rgb)
    finally:
        movie.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "discs", "replay", "consolidate", "quarter", "third", "dual-replay", "long"):
        parser.add_argument("--"+name, type=Path, required=True)
    render(**vars(parser.parse_args()))
