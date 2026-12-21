"""Task 00237. Revisit the same open reconstruction and motion tests at fixed width.

The edge and visibility measurements use real +13 to +16 clips. Displacement
and projection instead use only the four observations ending at the origin.
All comparisons use the preselected 40k and 80k endpoints.
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

import duration_train as D
import printed_check as P
import printed_objects as O
from printed_scores import passes
import width_eval as W
import width_motion as M
import width_projection as J
import width_split as S


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(vision, model):
    """Require an exact replay of the original 40k weights before any CPU measurements."""
    prior = torch.load(vision / "vision_40000.pt", map_location="cpu", weights_only=True)
    if prior["model"] != model.cfg or prior["tick"] != 40000 or prior["seed"] != 1:
        raise ValueError("Changed 40k visual configuration")
    torch.testing.assert_close(model.state_dict(), prior["state"], rtol=0, atol=0)


def quality(out, vision, models, shared, corpus):
    objects, edges = W.moving(models, shared)
    train = P.corpus("train", corpus)
    frames = P.render(train[:4096], 16)
    rows = {}
    for tick, model in models.items():
        text, _ = P.check(model, 16, train)
        text.update(text_pass=passes(text), codec=digest(out / f"vision_{tick}.pt"))
        if tick == 40000:
            W.check_reference(vision, objects[tick], dict(text, codec=digest(vision / "vision_40000.pt")))
        for name in ("balanced", "prose"):
            t = text[name]["total"]
            text[name].update(accuracy=t["correct"]/t["total"], clear_accuracy=t["clear_correct"]/t["total"],
                              legible=t["clear"]/t["total"])
        scores = edges[tick]
        scores["text"] = W.edges(frames, P.reconstruct(model, frames, 0))
        mean = fmean(scores[d]["edge_rmse"] for d in W.DOMAINS)
        letters = S.letters(model, corpus, scores["text"])
        discs, food = S.discs(model, shared, scores["discs"])
        split = dict(text=letters, discs=discs, food=food)
        passed = text["text_pass"] and objects[tick]["objects_pass"]
        rows[str(tick)] = dict(width=64, parameters=sum(p.numel() for p in model.parameters()),
                               code_bytes=4096, edges=scores, mean_edge_rmse=mean, text=text,
                               objects=objects[tick], passed=passed, split=split)
        print(tick, "mean edge RMSE", mean, "food contrast (%)", discs["food"]["contrast_pct"],
              "pass", passed, flush=True)
    return rows


def motion(runs):
    """Pool all tracks for the total. Preserve per-recording readings for the original comparison."""
    rows = {r: {key: M.summary(arr) for key, arr in row.items()} for r, row in runs.items()}
    total = {key: M.summary(np.concatenate([r[key] for r in runs.values()]))
             for key in ("stationary", "original", "reconstructed")}
    return dict(total=total, runs=rows)


def projection(rows):
    straight = np.concatenate([s for s, _ in rows])
    masks = dict(all=np.ones_like(straight), straight=straight, other=~straight)
    result = {}
    for label in ("original", "reconstructed"):
        error = np.concatenate([r[label] for _, r in rows])
        result[label] = {key: M.summary(error[mask]) for key, mask in masks.items()}
    return result


def tracks(models, shared, rows):
    """Share each recording across saves. Verify raw tracks and the future-derived scoring mask."""
    runs, projected = {k: {} for k in models}, {k: [] for k in models}
    for name, seed in O.E.EXAMS.items():
        exam = O.recording(shared, "discs", name)
        baseline = None
        for tick, model in models.items():
            errors = M.errors(exam, model)
            straight, future = J.project(exam, model)
            if straight.shape != (256, 2) or straight.dtype != bool:
                raise ValueError("Expected two food tracks at each of 256 starts")
            for a in (*errors.values(), *future.values()):
                if a.shape != straight.shape or not np.isfinite(a).all():
                    raise ValueError("Invalid motion errors")
            raw = (straight, errors["stationary"], errors["original"], future["original"])
            if baseline is None:
                baseline = raw
            for a, b in zip(raw, baseline, strict=True):
                np.testing.assert_array_equal(a, b, strict=True)
            runs[tick][str(seed)] = errors
            projected[tick].append((straight, future))
        del exam
    for tick in models:
        rows[str(tick)].update(motion=motion(runs[tick]), projection=projection(projected[tick]))


def check_40k(vision, width, row):
    """Compare every field of the original width row and all three follow-up studies."""
    prior = json.loads((width / "width.json").read_text())["widths"]["64"]
    if digest(vision / "vision_40000.pt") != prior["text"]["codec"]:
        raise ValueError("Original 40k checkpoint digest changed")
    # Only the serialized file digest can differ after a tensor-identical replay.
    prior["text"]["codec"] = row["text"]["codec"]
    for key in ("split", "motion", "projection"):
        prior[key] = json.loads((width / "followup" / f"{key}.json").read_text())
    if set(prior) != set(row):
        raise ValueError("Unexpected 40k score fields")
    for k in prior:
        if prior[k] != row[k]:
            raise ValueError(f"Changed vm-00221 40k reading for {k}")


def comparison(before, after):
    if before["n"] != after["n"]:
        raise ValueError("Unpaired motion target counts")
    median = after["median"] - before["median"]
    hits = after["within_two"] - before["within_two"]
    return dict(median_change=median, within_two_change=hits, median_improved=median < 0, within_two_improved=hits > 0)


def decision(rows):
    a, b = rows["40000"], rows["80000"]
    old, new = a["mean_edge_rmse"], b["mean_edge_rmse"]
    gain = b["split"]["discs"]["food"]["contrast_pct"] - a["split"]["discs"]["food"]["contrast_pct"]
    delta = dict(displacement=comparison(a["motion"]["total"]["reconstructed"],
                                         b["motion"]["total"]["reconstructed"]))
    for subset in ("all", "straight"):
        delta["projection_"+subset] = comparison(a["projection"]["reconstructed"][subset],
                                                 b["projection"]["reconstructed"][subset])
    return dict(start=40000, end=80000, edge_rmse_reduction_pct=100*(old-new)/old,
                checks_pass=b["passed"], visibly_promising=b["passed"] and 100*new <= 95*old,
                food_contrast_gain_pp=gain, food_gain_at_least_5pp=gain >= 5, motion=delta)


def evaluate(out, vision, shared, corpus, width):
    models = {tick: D.load(out, tick, device="cpu") for tick in D.SAVES}
    source(vision, models[40000])
    for net in models.values():
        if (net.training or net.cfg != models[40000].cfg or net.cfg["code"] != 64 or net.clip != 4
                or net.grid != 4 or any(p.requires_grad or p.device.type != "cpu" for p in net.parameters())):
            raise ValueError("Expected fixed, frozen CPU visual models")
    rows = quality(out, vision, models, shared, corpus)
    tracks(models, shared, rows)
    check_40k(vision, width, rows["40000"])
    return dict(saves=list(D.SAVES), width=64, grid=4, clip_frames=4, edge_threshold=W.THRESHOLD,
                original_bytes=16384, checkpoints=rows, decision=decision(rows))


def main(out, vision, shared, corpus, width):
    report = evaluate(out, vision, shared, corpus, width)
    tmp = out / "duration.tmp.json"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    tmp.replace(out / "duration.json")
    print(report["decision"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "shared", "corpus", "width"):
        parser.add_argument("--"+name, required=True, type=Path)
    torch.set_num_threads(4)
    main(**vars(parser.parse_args()))
