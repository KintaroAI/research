"""vm483. Matched open forecasts, sharp-template boards and continuous error reductions."""
import json

import numpy as np

import boardvision_scores as boards
import slow_vision as experiment
import vision_drift as drift
import vision_drift_score as old
from vision_drift import require


def names(cfg):
    rows = dict(experiment.CONTROLS)
    for label in experiment.RATES:
        rows[label+"500"] = (label,500)
        if not any(cfg["decisions"][label]["stop"].values()):
            rows[label+"3000"] = (label,3000)
    return rows


def verdict(orig, standard, now):
    losses = {w:orig[w]["forecast"]["hits"] - now[w]["forecast"]["hits"] for w in experiment.WORLDS}
    retained = all(10*lost < orig[w]["forecast"]["n"] for w,lost in losses.items())
    gain = {}
    for key in ("edge_mae","object_mae"):
        delta = orig["cursor"][key] - standard["cursor"][key]
        require(delta > 0, "Missing standard-rate gain")
        gain[key] = (orig["cursor"][key]-now["cursor"][key])/delta
    exact = now["cursor"]["exact_clips"]*100 >= 95*now["cursor"]["clips"]
    acquired = exact and all(x >= .75 for x in gain.values())
    return dict(lost=losses,retained=retained,improvement_fraction=gain,exact=exact,
                acquired=acquired,passed=acquired and retained)


def score(out,data):
    experiment.sources(data)
    cfg = json.loads((out/"config.json").read_text())
    require(cfg["inputs"] == experiment.INPUTS and cfg["rates"] == experiment.RATES,"Input record")
    arms = names(cfg)
    rows = {name:dict(arm=arm,step=tick) for name,(arm,tick) in arms.items()}
    prior = json.loads((data/"exp_00437/summary.json").read_text())["arms"]
    with np.load(data/"exp_00437/samples.npz") as samples:
        fields = [samples[k] for k in ("target","starts","actions","group")]
    for name,(arm,tick) in arms.items():
        with np.load(out/"pixels"/f"Cursor_{name}.npz") as f:
            row = rows[name]["cursor"] = boards.score(f["frames"],*fields)
        if name in experiment.CONTROLS:
            require(row == prior[arm][str(tick)]["0"], "vm437 mismatch")
        print(name,"exact",row["exact_clips"],"edge",row["edge_mae"],"occupied",row["object_mae"])
    outcomes = {}
    prior = json.loads((data/"exp_00482/summary.json").read_text())
    for world,read in zip(experiment.WORLDS,(old.letters,old.motion),strict=True):
        base = {}
        for name in arms:
            metrics = rows[name][world] = {}
            with np.load(out/"pixels"/f"{world}_{name}.npz") as f:
                for kind in drift.KINDS:
                    values = read(f[kind])
                    if name == "Original":
                        base[kind] = values["hit"]
                    metrics[kind] = old.metrics(values,base[kind])
                    for key,signal in values.items():
                        outcomes[f"{world}_{name}_{kind}_{key}"] = signal
            if name in experiment.CONTROLS:
                require(metrics == prior[world]["arms"][name], "vm482 mismatch")
            print(world,name,[r["hits"] for r in metrics.values()],flush=True)
    for name,row in rows.items():
        if row["step"]:
            row["assessment"] = verdict(rows["Original"],rows["Both"+str(row["step"])],row)
            print(name,row["assessment"],flush=True)
    for label,decision in cfg["decisions"].items():
        counts = {w:rows[label+"500"][w]["forecast"]["by_recording"] for w in experiment.WORLDS}
        base = {w:rows["Original"][w]["forecast"]["by_recording"] for w in experiment.WORLDS}
        require(decision == dict(at500=counts, stop=experiment.stop(base,counts)), "Stop count disagreement")
    with (out/"outcomes.npz").open("xb") as f:
        np.savez_compressed(f,**outcomes)
    drift.write(out/"summary.json",dict(arms=rows, decisions=cfg["decisions"]))


if __name__ == "__main__":
    score(*drift.arguments())
