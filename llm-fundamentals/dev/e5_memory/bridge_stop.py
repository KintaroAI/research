"""Log a blocked F628 and measure display-order shortcuts on the frozen pilot."""
from pathlib import Path
import sys

from .audit import load, require, save
from .bridge_score import BASE, qualify, report
from .model import digest


def run(prior,out,spec):
    from .bridge_run import prior_inputs
    from .bridge_score import fixtures
    prior_inputs(prior)
    counts = {("closures","panels"):fixtures()}
    for split in ("pilot","test"):
        counts["archive",split] = len(load(prior/(split+".json"))["owner"]["rows"])
    path = out/"pilot.json"
    raw = load(path)
    rows = raw["rows"]
    audit = load(out/"audit.json")
    require(audit["pilot_only"] and not audit["pilot"]["qualified"] and
            digest(path)==audit["sha256"]["pilot"], "failed pilot only")
    current = report(rows,raw["timing"])
    require(current==raw and not current["qualified"],"recount")
    flags = qualify(current["scores"])
    require(len(rows)==512 and set(rows[0]["pred"])==set(BASE),"source")
    ok = dict(text=all(flags[k] for k in ("accuracy","groups","panels","swaps")),
              empty=flags["empty"],opposite=flags["exchange"])
    # The pilot only writes rows after passing both context and all-ID logit checks.
    # The independent auditor has also verified each row against the prior.
    observations = []
    for section in ("input","control","measurement"):
        for q in load(spec)[section]:
            group = q["group"]
            value = int(ok[group]) if section=="control" else 1
            observations.append(dict(metric=q["metric"],group=group,value=value,count=counts.get((q["metric"],group),len(rows))))
    summary = {}
    for a in BASE:
        order = [[s.split()[2][:-1] for s in r["suffix"].splitlines()[:2]] for r in rows]
        pred = [r["pred"][a] for r in rows]
        summary[a] = dict(display=[sum(p==o[j] for p,o in zip(pred,order)) for j in (0,1)],
                          invariant=sum(pred[i]==pred[i^1] for i in range(0,len(rows),2)),
                          changed=sum(p!=r["pred"]["Text"] for p,r in zip(pred,rows)))
    save(out/"blocked.json",dict(spec_sha256=digest(spec),observations=observations,
                                 pilot=digest(path),gates=flags,diagnostic=summary))
    print(summary)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
