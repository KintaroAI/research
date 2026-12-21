"""Tasks 00260–263. Compare the same held-out observations across recall interventions."""
import argparse
import json
from pathlib import Path

import imageio_ffmpeg

import recall_media as R


SWAP = ("Swap",)
REPLAY = ("Replay",)
MEMORY = ("Live", "Slow")
SAVINGS = ("Main", "Back500", "Back750", "Back1000")
VARIANTS = ("After gap", *(f"Block {k}" for k in range(1, 7)), "Input", "Readout", "Before gap")
REBUILT = ("Rebuilt", None)


def schedule(out):
    groups = [arms for arms in (SWAP, REPLAY, MEMORY, SAVINGS)
              if any((out/arm/"info.json").exists() for arm in arms)]
    if len(groups) != 1:
        raise ValueError("Expected one trace experiment")
    plan = {}
    for arm in groups[0]:
        if arm == "Swap":
            expected = list(range(10))
        elif arm == "Replay":
            expected = [0, *range(40000, 246000, 41000), 246000]
        elif arm in MEMORY:
            expected = [0, 3000, 12000, 48000, 96000, 144000, 192000, 240000]
        elif arm == "Main":
            expected = [0, 120000, 260000, 385000, 510000, 635000, 760000]
        else:
            expected = [0, 500, 1000, 2000, 6000]
        saves = json.loads((out/arm/"info.json").read_text())["saves"]
        if saves != expected:
            raise ValueError(f"Wrong saves for {arm}")
        plan[arm] = saves
    return plan


def gap(ticks):
    return "1M" if ticks == 1000000 else f"{ticks//1000}k"


def checkpoint(key):
    arm, t = key
    if arm == "Swap":
        return VARIANTS[t] if t in (0, 9) else "Restore "+VARIANTS[t]
    if arm == "Replay":
        if t == 0:
            return "Start"
        if t == 246000:
            return "After replay 6 · 246k total"
        return f"Before replay {1+t//41000} · {t//1000}k total"
    if arm in MEMORY:
        return ("Combined" if arm == "Live" else "Slow only")+f" · {t:,} A ticks"
    if arm == "Main":
        return f"Main · {gap(240000+t)} away"
    return f"{gap(int(arm[4:])*1000)} away · {t:,} back"


def trial(plan):
    if tuple(plan) == SWAP:
        stages = []
        for name, ids in (("Blocks 1 to 3", [1, 2, 3]), ("Blocks 4 to 6", [4, 5, 6]),
                          ("Input and readout", [7, 8])):
            keys = [("Swap", t) for t in (9, 0, *ids)]
            headings = [VARIANTS[t] for _, t in keys]
            if len(ids) == 2:
                keys.append(REBUILT)
                headings.append("Rebuilt")
            stages.append(R.Stage(name, keys, headings))
        return R.Trial("Can one restored block recover Discs?",
                       "The gap is 240k ticks on A alone. Each intervention restores one earlier group in the later model.",
                       "No training. Input includes embeddings. Readout includes the final normalization.", stages)
    if tuple(plan) == REPLAY:
        stages = []
        for start in (1, 4):
            visits = range(start, start+3)
            keys = [("Replay", plan["Replay"][j]) for j in (0, *visits, -1)]
            headings = ["Start", *(f"Before {j}" for j in visits), "After 6"]
            stages.append(R.Stage(f"Before replays {start} to {start+2}", keys, headings))
        return R.Trial("Can replay preserve Discs?",
                       "After each 40k ticks of A, the predictor revisits two previously seen Discs episodes.",
                       "Each replay lasts 1,000 ticks. Start and After 6 stay fixed for comparison.", stages)
    if tuple(plan) == MEMORY:
        ticks = (0, 48000, 96000, 192000, 240000)
        stages = [R.Stage(name, [(arm, t) for t in ticks], ["Start", *(gap(t) for t in ticks[1:])])
                  for arm, name in zip(MEMORY, ("Combined weights", "Slow weights alone"), strict=True)]
        return R.Trial("Do slow weights preserve Discs?",
                       "Only A appears for 240k ticks. The columns show elapsed letter training in one predictor.",
                       "The combined weights learn. Each slow-only prediction uses the same checkpoint without the fast residual.", stages)
    stages = [R.Stage(name, [(arm, t) for arm in SAVINGS[1:]], ["500k away", "750k away", "1M away"])
              for name, t in (("Before return", 0), ("After 2k Discs ticks", 2000), ("After 6k Discs ticks", 6000))]
    return R.Trial("Can Discs return after a million ticks?",
                   "Three copies leave the A-only run at different times. Each returns to the same 6,000 Discs frames.",
                   "Each branch resets its optimizer. The headings give total A ticks since the last Discs training.", stages)


def views(examples):
    """Supply the reconstruction column separately from the predictor variants."""
    return [[s._replace(forecasts={**s.forecasts, REBUILT: s.optical}) for s in pair] for pair in examples]


def gallery(spec, examples, path):
    keys = list(examples[0][0].forecasts)
    stages = spec.stages
    if keys[0][0] == "Swap":
        focus = [("Swap", 0), ("Swap", 9)]
    elif keys[0][0] == "Replay":
        focus = [stages[0].keys[1], stages[-1].keys[-2]]
    elif keys[0][0] == "Live":
        focus = [stage.keys[-1] for stage in stages]
    else:
        focus = [stages[1].keys[0], stages[1].keys[-1]]
    data = dict(description=spec.description, detail=spec.detail,
                keys=keys, names=[checkpoint(key) for key in keys],
                focus=[keys.index(key) for key in focus],
                examples=[[R.C.payload(s, keys) for s in pair] for pair in examples],
                letters=[R.symbol(i, True) for i in range(R.BLANK+1)])
    html = R.HTML.replace("HEADLINE", spec.title).replace("PAYLOAD", json.dumps(data, separators=(",", ":")))
    path.write_text(html, encoding="utf-8")


def render(out):
    plan = schedule(out)
    spec, examples = trial(plan), R.load(out, plan)
    (out/"videos").mkdir(exist_ok=True)
    (out/"images").mkdir(exist_ok=True)
    gallery(spec, examples, out/"comparison.html")
    examples = views(examples)
    R.still(spec, examples, out/"images"/"forecast.png")
    movie = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"), R.SIZE, fps=12, codec="libx264",
                                        quality=None, output_params=["-crf", "10", "-threads", "2"])
    movie.send(None)
    try:
        for pair in examples:
            for stage, h, repeats in R.sequence(spec):
                rgb = R.frame(spec, pair, stage, h).tobytes()
                for _ in range(repeats):
                    movie.send(rgb)
    finally:
        movie.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
