"""Task 00382. Episode-by-episode training choices and independently routed open forecasts."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from assignment_eval import HORIZON, ROWS, SAMPLES
from assignment_media import boards
import cross_data
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from suffix_media import panel
from synapse_media import save
from veto_media import title

WORLD = ("A", "D", "Discs")
FORCED = ("First", "Second", "Third", "Fourth", "Fifth")
SLOTS = ("#315c9b", "#bc560e", "#00806d", "#7b54b0", "#ab3957")
METRICS = ("A", "D", "joint", "Discs", "poison")
HEADERS = ("A", "D", "Joint", "Food", "Poison")
AGE = {"A": 3, "D": 3, "Discs": 0}
RULE = "Greedy picks the smallest error. Quarter switches only for an error reduction greater than 25%."


def timeline(plan, visits):
    starts, expanded = [0], []
    for world, number, length in visits:
        expanded.extend((world, i) for i in range(number, number+length))
        starts.append(len(expanded))
    if tuple(expanded) != tuple(plan) or not plan:
        raise ValueError("Episode identities differ from the visit schedule")
    return np.array(starts, np.int64)


def switches(writers, bounds):
    """Return handoffs within a visit and at its first episode separately."""
    change = writers[1:] != writers[:-1]
    entering = int(change[bounds[1:-1]-1].sum())
    return int(change.sum())-entering, entering


def training_inputs(plan, tape, hashes):
    # Sample four real frames beginning at selection. The tick on the screen
    # refers to the writer decision, which precedes this episode's updates.
    frames = np.load(tape, mmap_mode="r", allow_pickle=False)
    sample = np.empty((len(plan), 4, 64, 64), np.uint8)
    for j, (world, index) in enumerate(plan):
        x = cross_data.frames(world, index, frames)
        np.testing.assert_array_equal(np.frombuffer(hashlib.sha256(x).digest(), np.uint8), hashes[j])
        sample[j] = x[[23, 30, 37, 44]]
    return sample


@lru_cache(maxsize=12)
def examples(path):
    """Only use the stored observed losses and forecast examples, never the test labels."""
    result = {}
    with np.load(path) as f:
        for w in WORLD:
            loss, samples = f[w+"_loss"], f[w+"_sample"]
            if (loss.shape != (ROWS[w], 2) or not np.isfinite(loss).all() or (loss < 0).any()
                    or samples.shape != (len(SAMPLES[w]), 8, 64, 64) or samples.dtype != np.uint8):
                raise ValueError(f"Invalid forecast examples in {path}")
            index = SAMPLES[w].index(128*AGE[w])
            result[w] = loss.sum(1), samples[index, HORIZON[w]-1].copy()
    return result


def choose(experts, counts, world):
    """Recompute the open selector and check aggregate counts before picking one example."""
    selection = np.argmin(np.stack([e[world][0] for e in experts]), axis=0)
    np.testing.assert_array_equal(np.bincount(selection, minlength=5), counts)
    slot = int(selection[128*AGE[world]])
    return slot, experts[slot][world][1]


def read_arm(out, name, ticks, n, load_weights):
    folder = out/name
    with np.load(folder/"training.npz") as f:
        chosen, hashes = f["chosen"], f["sha256"]
    if chosen.shape != (n,) or chosen.dtype != np.uint8 or (chosen >= 5).any():
        raise ValueError("Invalid episode writers")
    root = folder/"forecasts" if (folder/"forecasts").is_dir() else out/"forecasts"
    scores, previews = {}, {}
    for tick in ticks:
        rows = json.loads((folder/f"test_{tick}.json").read_text())
        if not all(0 <= rows[r]["pct"][m] <= 100 for r in ("Auto", *FORCED) for m in METRICS):
            raise ValueError("Invalid open scores")
        scores[tick] = rows
        experts = [examples(root/(hashlib.sha256(w).hexdigest()+".npz"))
                   for w in load_weights(folder, tick)]
        if len(experts) != 5:
            raise ValueError("Expected five Transformers")
        previews[tick] = {w: choose(experts, rows["Auto"]["choice"][w], w) for w in WORLD}
    return SimpleNamespace(name=name, chosen=chosen, hashes=hashes, scores=scores, previews=previews)


def read(out, tape, spec, number=367):
    """An episode study can supply a new plan, checks and checkpoint loader."""
    plan, visits, ticks = spec.PLAN, spec.VISITS, spec.SAVES
    bounds = timeline(plan, visits)
    if (len(spec.ARMS) != 2 or ticks[0] or ticks[-1] != 500*len(plan)
            or any(t % 500 for t in ticks) or not set(500*bounds).issubset(ticks)):
        raise ValueError("Need two policies and a reading at every visit boundary")
    runs = [read_arm(out, name, ticks, len(plan), spec.load_weights) for name in spec.ARMS]
    np.testing.assert_array_equal(runs[0].hashes, runs[1].hashes)
    frames = training_inputs(plan, tape, runs[0].hashes)
    default = RULE if tuple(spec.ARMS) == ("Greedy", "Quarter") else "The observer sees world names. The models see only the images."
    return SimpleNamespace(number=number, runs=runs, plan=plan, ticks=ticks, visits=visits,
                           rule=getattr(spec, "MEDIA_RULE", default),
                           bounds=bounds, frames=frames, truth=boards())


def strip(p, data, left, y, until, height):
    """One column per episode. Preserve narrow one-episode changes and hide future choices."""
    step = (932-left)/len(data.plan)
    for j, (w, _, _) in enumerate(data.visits):
        a, b = left+step*data.bounds[j:j+2]
        p.text((a+b)/2, y-22, w, 15, NOTE, True, "mm")
    for i, r in enumerate(data.runs):
        top = y+i*(height+13)
        p.text(28, top+height/2, r.name, 16, INK, True)
        p.box(left, top, 932, top+height, PALE)
        for j, slot in enumerate(r.chosen[:until]):
            p.box(left+step*j, top, left+step*(j+1)-.5, top+height, SLOTS[slot])
        for j in data.bounds[1:-1]:
            p.box(left+step*j-1, top-3, left+step*j+.5, top+height+3, INK)
    if until < len(data.plan):
        x = left+until*step
        p.box(x, y-4, x+1, y+2*height+17, INK)


def writers(data):
    p = Page()
    title(p, data, "TRAINING", f"{len(data.plan)} episodes    ·    {len(data.plan)*500:,} ticks",
          "Which Transformer learns each episode?")
    p.text(28, 108, "One column per 500 ticks. The chosen model gets 469 updates. Vertical lines separate visits.", 16, NOTE)
    for j, color in enumerate(SLOTS):
        left = 29+182*j
        p.box(left, 142, left+22, 164, color)
        p.text(left+32, 153, f"Model {j+1}", 16, color, True)
    strip(p, data, 147, 224, len(data.plan), 41)
    p.text(28, 362, "How often did the writer change?", 20, INK, True)
    for x, label in zip((222, 397, 587, 803),
                        ("Models used", "Inside visits", "At boundaries", "All handoffs"), strict=True):
        p.text(x, 403, label, 15, NOTE, True, "mm")
    for i, r in enumerate(data.runs):
        inside, boundary = switches(r.chosen, data.bounds)
        y = 441+46*i
        p.box(28, y-20, 932, y+20, PALE)
        p.text(40, y, r.name, 16, INK, True)
        values = (f"{len(np.unique(r.chosen))} of 5", f"{inside} of {len(data.plan)-len(data.visits)}",
                  f"{boundary} of {len(data.visits)-1}", str(inside+boundary))
        for x, label in zip((222, 397, 587, 803), values, strict=True):
            p.text(x, y, label, 17, INK, True, "mm")
    p.text(28, 541, "The models use frames 1–16 to predict observed frames 17–24. Only the selected model learns.", 15, NOTE)
    p.text(28, 571, data.rule, 15, NOTE)
    return p


def training(data, index):
    p = Page()
    visit = int(np.searchsorted(data.bounds[1:], index, side="right"))
    world = data.plan[index][0]
    title(p, data, "WRITER CHOICE", f"Episode {index+1} of {len(data.plan)}    ·    tick {500*index+24:,}",
          f"Visit {visit+1}    /    {world}")
    p.text(28, 108, "Each colored square identifies the one Transformer chosen to learn this episode.", 16, NOTE)
    for i, r in enumerate(data.runs):
        slot = r.chosen[index]
        y = 153+127*i
        p.text(347, y, r.name, 19, INK, True)
        if index:
            changed = slot != r.chosen[index-1]
            status = f"Switch from {r.chosen[index-1]+1} to {slot+1}" if changed else f"Keep model {slot+1}"
        else:
            status = f"Start with model {slot+1}"
        p.text(930, y, status, 16, SLOTS[slot], True, "rm")
        for j, color in enumerate(SLOTS):
            x = 349+121*j
            p.box(x, y+25, x+97, y+100, color if slot == j else PALE)
            p.text(x+48, y+62, str(j+1), 26, "white" if slot == j else NOTE, True, "mm")
    p.text(163, 411, "Training frames 24, 31, 38, 45", 15, NOTE, True, "mm")
    strip(p, data, 147, 462, index+1, 27)
    p.text(28, 565, data.rule, 15, NOTE)
    for frame in data.frames[index]:
        panel(p, 163, 135, 252, frame)
        yield p, 1


def forecast(data, tick):
    p = Page()
    title(p, data, "OPEN TEST", f"Checkpoint    ·    {tick:,} ticks", "Who predicts each held-out example?")
    p.text(28, 106, "Colored squares mark the model selected for this example. Percentages cover all test histories.", 15, NOTE)
    for x, label in zip((211, 355, 549, 806), ("Last input", "Answer", *(r.name for r in data.runs)), strict=True):
        p.text(x, 146, label, 16, INK, True, "mm")
    for i, w in enumerate(WORLD):
        y = 168+i*129
        last, truth = data.truth[w, AGE[w]]
        p.text(28, y+42, w, 20, INK, True)
        p.text(28, y+74, f"Frame +{HORIZON[w]}", 15, NOTE)
        panel(p, 211, y, 110, last)
        panel(p, 355, y, 110, truth[HORIZON[w]-1])
        for j, r in enumerate(data.runs):
            x = 501+257*j
            slot, image = r.previews[tick][w]
            panel(p, x, y, 110, image)
            p.box(x+73, y+10, x+111, y+48, SLOTS[slot])
            p.text(x+92, y+29, str(slot+1), 18, "white", True, "mm")
            pct = r.scores[tick]["Auto"]["pct"][w]
            p.text(x+73, y+81, f"{pct:.2f}%", 16, INK, True)
    p.text(28, 575, "A and D share the same last image. Discs accuracy counts food positions within two pixels.", 15, NOTE)
    return p


def checkpoints(data):
    p = Page()
    title(p, data, "OPEN TEST", "A and D at +7    ·    Discs at +8", "Can the selector use both rules?")
    p.text(28, 107, "Each score uses the lowest-error model for each history. Joint requires both rules on conflicting cells.", 15, NOTE)
    # Up to six visit endpoints in the static view. The movie still shows every reading.
    ends = data.bounds[1:]*500
    shown = ends[np.unique(np.linspace(0, len(ends)-1, min(6, len(ends))).astype(int))]
    stages = [(0, "Start")] + [(t, data.plan[t//500-1][0]) for t in shown]
    for j, r in enumerate(data.runs):
        left = 229+361*j
        p.text(left+171, 151, r.name, 18, GOOD, True, "mm")
        for i, label in enumerate(HEADERS):
            p.text(left+33+69*i, 186, label, 14, NOTE, True, "mm")
    p.text(36, 186, "After", 15, NOTE, True)
    p.text(208, 186, "Tick", 15, NOTE, True, "rm")
    for i, (tick, w) in enumerate(stages):
        y = 223+39*i
        if i%2 == 0:
            p.box(28, y-18, 932, y+18, PALE)
        p.text(36, y, w, 15, INK, True)
        p.text(208, y, f"{tick:,}", 15, NOTE, False, "rm")
        for j, r in enumerate(data.runs):
            for k, key in enumerate(METRICS):
                value = r.scores[tick]["Auto"]["pct"][key]
                p.text(262+361*j+69*k, y, f"{value:.2f}", 14, INK, key == "joint", "mm")
    p.box(28, 497, 932, 498, PALE)
    p.text(28, 531, "Scores are percentages. Food and poison require a forecast within two pixels of the observed position.", 15, NOTE)
    p.text(28, 567, "A shifts all letters along a ring. D replaces each letter with a new one at the same position.", 15, NOTE)
    return p


def specialists(data):
    p = Page()
    tick = data.ticks[-1]
    title(p, data, "FINAL SPECIALISTS", f"After {tick:,} ticks", "Which skills does each model keep?")
    p.text(28, 105, "Episodes show training assignments. Accuracy tests one model at a time. Selection uses all five.", 15, NOTE)
    for k, name in enumerate(("Episodes", "Accuracy   /   %", "Test selections   /   %")):
        center = 288+256*k
        p.text(center, 155, name, 16, INK, True, "mm")
        p.box(center-116, 174, center+116, 175, PALE)
        for i, label in enumerate(("A", "D", "Discs" if k != 1 else "Food")):
            p.text(center+(i-1)*78, 195, label, 14, NOTE, True, "mm")
    worlds = np.array([w for w, _ in data.plan])
    for i, r in enumerate(data.runs):
        rows = r.scores[tick]
        for slot, key in enumerate(FORCED):
            y = 231+i*157+slot*29
            if slot%2 == 0:
                p.box(28, y-13, 932, y+13, PALE)
            if slot == 2:
                p.text(35, y, r.name, 15, INK, True)
            p.box(133, y-11, 155, y+11, SLOTS[slot])
            p.text(144, y, str(slot+1), 14, "white", True, "mm")
            for j, w in enumerate(WORLD):
                n = np.count_nonzero((worlds == w) & (r.chosen == slot))
                pct = rows[key]["pct"][w]
                use = 100*rows["Auto"]["choice"][w][slot]/ROWS[w]
                for k, label in enumerate((str(n), f"{pct:.2f}", f"{use:.1f}")):
                    p.text(288+256*k+(j-1)*78, y, label, 14, INK, False, "mm")
    p.text(28, 564, "A model with zero training episodes still has its pretrained weights and can make test predictions.", 15, NOTE)
    return p


def scenes(data, pages):
    yield forecast(data, 0), 2*FPS
    ends = set(500*data.bounds)
    checks = set(data.ticks)
    for i in range(len(data.plan)):
        yield from training(data, i)
        tick = (i+1)*500
        if tick in checks:
            yield forecast(data, tick), (2 if tick in ends else 1)*FPS
    for page in pages:
        yield page, 6*FPS


def render(out, vision, discs, tape, *, spec=None, number=367):
    if spec is None:
        import five_train as spec
    data = read(out, tape, spec, number)
    pages = writers(data), checkpoints(data), specialists(data)
    save(out, pages, scenes(data, pages))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "discs", "tape"):
        parser.add_argument("--"+name, type=Path, required=True)
    render(**vars(parser.parse_args()))
