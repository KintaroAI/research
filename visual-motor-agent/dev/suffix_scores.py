"""Task 00294. Evaluate observation-only routing at the two established horizons."""
import argparse
from pathlib import Path

import numpy as np

import cross_scores
from folio_eval import archive
import joint_scores
from priming_audit import require
import routing_probe
from stream_live import save
from suffix_model import DIGESTS, WORLDS


NAMES = ("Original","Later","Shuffled","Suffix","Informed")


def decide(loss):
    require(loss.ndim==3 and loss.shape[0]==2 and loss.shape[-1]==2
            and np.isfinite(loss).all(),"Invalid observation errors")
    return loss.sum(-1).argmin(0).astype(np.uint8)


def choices(evidence):
    selected = {world:decide(evidence[world+"_loss"]) for world in WORLDS}
    rng = np.random.default_rng([294,1])
    letters = np.concatenate([selected[w].reshape(7,128) for w in ("A","D")],1)
    shuffled = rng.permuted(letters,axis=1)
    arms = dict(Suffix=selected,Shuffled=dict(A=shuffled[:,:128].ravel(),D=shuffled[:,128:].ravel(),
                                              Discs=rng.permutation(selected["Discs"])))
    for name in ("Original","Later","Informed"):
        arms[name] = {k:np.full_like(v,int(name=="Later" or (name=="Informed" and k=="D")))
                      for k,v in selected.items()}
    return arms


def forecasts(source,key):
    items = []
    for t in DIGESTS:
        with np.load(source/"Reduced"/f"{key}_forecast_{t}.npz") as saved:
            items.append(saved["pixels"].reshape(-1,8,64,64))
    return np.stack(items)


def select(predictions,arm):
    output = {}
    first = {}
    for k,index in arm.items():
        picked = predictions[k][index,np.arange(len(index))]
        if k == "Discs":
            output[k] = picked[:,7].copy()
        else:
            letters = picked.reshape(7,128,8,64,64)
            output[k] = letters[:,:,6].copy()
            first[k] = letters[0].copy()
    return output,first


def record(out,arms,predictions,names=NAMES):
    targets = cross_scores.targets()
    out.mkdir(parents=True,exist_ok=True)
    save(out/"choices.npz",{k+"_"+w:arms[k][w] for k in names for w in WORLDS})
    results = {}
    for name in names:
        path = out/f"{name}.npz"
        pages,first = select(predictions,arms[name])
        save(path,pages)
        row = joint_scores.score(path,targets)
        row["timing"] = routing_probe.timing(first,targets)
        row["later"] = {k:int(v.sum()) for k,v in arms[name].items()}
        row["by_age"] = {k:arms[name][k].reshape(7,128).sum(1).tolist() for k in ("A","D")}
        results[name] = row
        print(name,row["pct"],row["later"],row["timing"],flush=True)
    return results


def score(out,source):
    with np.load(out/"evidence.npz") as evidence:
        arms = choices(evidence)
    results = record(out,arms,{k:forecasts(source,k) for k in WORLDS})
    primary = results["Suffix"]
    margin = primary["pct"]["joint"]-max(results[k]["pct"]["joint"] for k in NAMES[:3])
    gap = results["Informed"]["pct"]["joint"]-primary["pct"]["joint"]
    archive(out/"summary.json",dict(arms=results,margin=margin,gap=gap,
                                  advance=margin>=10 and joint_scores.passes(primary)),False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("out","source"):
        parser.add_argument("--"+k,type=Path,required=True)
    score(**vars(parser.parse_args()))
