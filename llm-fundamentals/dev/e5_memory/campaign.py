"""Small common helpers for reporting and rechecking open-memory lab admission."""
from pathlib import Path
import sys

from .audit import load, require, save
from .model import digest


class Setup:
    def __init__(self, out, spec):
        self.out,self.spec = out,spec
        self.rows = []

    def passed(self,metric,group,n):
        self.rows.append(dict(metric=metric,group=group,value=1,count=int(n)))
        print(metric,group,n,flush=True)

    def finish(self,files=(),**details):
        target = self.out/"qualification.json"
        require(not target.exists(), "fresh qualification required")
        save(target,dict(spec_sha256=digest(self.spec),observations=self.rows,
                         files={f:digest(self.out/f) for f in files},**details))
        verify(self.out,self.spec)


def verify(out,spec):
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0,str(root))
    from research_lab.preflight import Requirement, assess
    doc,evidence = load(spec),load(out/"qualification.json")
    require(evidence["spec_sha256"]==digest(spec) and doc["plan_sha256"]==digest(root/doc["plan"]),
            "spec or plan drift")
    for f,h in evidence["files"].items():
        require(digest(out/f)==h,("qualified input changed",f))
    tests = [Requirement(**v) for t in ("input","control","measurement") for v in doc[t]]
    obs = {(v["metric"],v["group"]):(v["value"],v["count"]) for v in evidence["observations"]}
    require(len(tests)==len(obs)==len(evidence["observations"]) and
            assess(doc["claim"],tests,obs)["passed"],"setup failed")
    print(len(tests),"admission checks passed",flush=True)
    return evidence
