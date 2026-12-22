"""Task 00304. Score only the forecasts selected by each frozen lookup."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np

import cross_scores
from folio_eval import archive
import joint_scores
from keys_model import METHODS, READINGS, WORLDS
from priming_audit import require

FORECASTS = "d1c2d3d2a4276d900d3c63f767d97b89284e9c7814be3a1907ba90a403bbfb40"


def decisions(reference,rows):
    lag = rows["Lag"]
    useful = joint_scores.passes(lag) and all(lag["pct"][k]>=reference["pct"][k]-2
                                             for k in ("joint","D","Discs"))
    order = all(lag["pct"]["joint"]>=rows[k]["pct"]["joint"]+10 for k in ("Static","Scrambled"))
    return dict(useful=useful,order=order)


def measure(routes,images,reference,targets):
    selected = {}
    for key,ids in routes.items():
        selected[key] = images[key][ids,np.arange(len(ids))]
        if key!="Discs":
            selected[key] = selected[key].reshape(7,128,64,64)
    with BytesIO() as buf:
        np.savez(buf,**selected)
        buf.seek(0)
        row = joint_scores.score(buf,targets)
    p = row["Discs"]["poison"]
    row["pct"]["poison"] = 100*p["hits"]/p["n"]
    row["choice"] = {w:np.bincount(r,minlength=3).tolist() for w,r in routes.items()}
    row["agree"] = {w:int((r==reference[w]).sum()) for w,r in routes.items()}
    return row


def score(out,parent):
    path = parent/"Three"/"test_816000.npz"
    require(hashlib.sha256(path.read_bytes()).hexdigest()==FORECASTS,"Wrong parent forecasts")
    with np.load(path) as f:
        images = {k:f[k+"_pixels"] for k in WORLDS}
        ref = {k:f[k+"_loss"].sum(-1).argmin(0).astype(np.uint8) for k in WORLDS}
        for k in WORLDS:
            np.testing.assert_array_equal(ref[k],f[k+"_choice"],strict=True)
    targets = cross_scores.targets()
    baseline = measure(ref,images,ref,targets)
    recorded = json.loads(path.with_suffix(".json").read_text())["Auto"]
    require(all(recorded[k]==baseline[k] for k in recorded),"Changed baseline")
    rows = {str(t):{} for t in READINGS}
    with np.load(out/"keys.npz") as f:
        for i,t in enumerate(READINGS):
            for j,m in enumerate(METHODS):
                routes = {w:f[w+"_route"][i,j] for w in WORLDS}
                row = measure(routes,images,ref,targets)
                rows[str(t)][m] = row
                print(t,m,row["pct"],row["agree"],flush=True)
    flags = decisions(baseline,rows[str(READINGS[-1])])
    print(flags)
    archive(out/"summary.json",dict(results=rows,reference=baseline,**flags),False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out","parent"):
        p.add_argument("--"+key,type=Path,required=True)
    score(**vars(p.parse_args()))
