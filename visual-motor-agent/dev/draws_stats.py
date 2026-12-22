"""Task 00291. Quantify paired cue variation without treating worlds as independent."""
import argparse
import json
from pathlib import Path

import numpy as np

from draws_run import POLICIES, SCHEDULES, SEEDS
from folio_eval import archive
from priming_audit import require


def distribution(values):
    q = np.quantile(values,[.05,.5,.95],method="inverted_cdf")
    return dict(mean=float(np.mean(values)),p05=float(q[0]),median=float(q[1]),p95=float(q[2]))


def paired(saving):
    result = distribution(saving)
    se = float(saving.std(ddof=1)/np.sqrt(saving.size))
    return dict(**result,wins=int((saving > 0).sum()),ties=int((saving == 0).sum()),
                losses=int((saving < 0).sum()),mcse=se,lower=result["mean"]-2*se)


def summarize(rows, key):
    table = {}
    for name in POLICIES:
        table[name] = {field:np.array([r[key][name][field] for r in rows])
                       for field in rows[0][key][name]}
        require(all(np.isfinite(x).all() for x in table[name].values()),"Invalid measurement")
    result = {}
    base = table["Four"]
    for name,d in table.items():
        saving = base["errors"]-d["errors"]
        require((saving == 16*(d["saved"]-d["recovery"])).all(),
                "Net wrong forecasts do not explain the error difference")
        result[name] = {k:distribution(v) for k,v in d.items()}
        result[name]["vs_four"] = paired(saving)
        result[name]["frames_saved"] = paired(base["wrong_frames"]-d["wrong_frames"])
        if key != "live":
            joint = d["joint"] >= 95
            gaps = (d["gap48"] >= 90) & (d["gap64"] >= 90)
            result[name].update(joint_pass=int(joint.sum()),gaps_pass=int(gaps.sum()),
                                both_pass=int((joint & gaps).sum()))
    three = table["Three"]
    for other in ("Two","Shuffled"):
        result["Three"]["vs_"+other.lower()] = paired(table[other]["errors"]-three["errors"])
    if key == "live":
        groups = {}
        for count in np.unique(three["false"]):
            idx = three["false"] == count
            diff = (base["errors"]-three["errors"])[idx]
            groups[str(count)] = dict(n=int(idx.sum()),wins=int((diff>0).sum()),
                                      ties=int((diff==0).sum()),losses=int((diff<0).sum()),
                                      letters=float(diff.mean()),saved=float(three["saved"][idx].mean()),
                                      recovery=float(three["recovery"][idx].mean()))
        result["Three"]["by_false_count"] = groups
    return result


def evaluate(table,n):
    x = table["Three"]
    gains = x["vs_four"]
    return dict(mean_supported=gains["lower"] > 0, frequent_win=4*gains["wins"] >= 3*n,
                saves_time=x["frames_saved"]["mean"] > 0,
                beats_alternatives=all(x[k]["mean"] < table[a][k]["mean"]
                                       for k in ("errors","false") for a in ("Two","Shuffled")))


def stats(out):
    rows = json.loads((out/"draws.json").read_text())
    require([r["seed"] for r in rows] == list(SEEDS),"Expected 512 fresh paired cue draws")
    result = {key:summarize(rows,key) for key in SCHEDULES}
    checks = evaluate(result["live"],len(rows))
    result.update(checks=checks, prefer_three_given_familiar_parity=all(checks.values()),
                  draws=len(rows),correct_preference=sum(r["preference"] is True for r in rows))
    archive(out/"summary.json",result,False)
    for key in SCHEDULES:
        for name in POLICIES:
            row = result[key][name]
            print(key,name,"letter errors",row["errors"],"vs Four",row["vs_four"])
    print("Three vs Four",checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    stats(p.parse_args().out)
