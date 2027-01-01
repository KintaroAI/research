"""Run the lab's actual numerical tests again on reproduction, without a live ledger."""
from pathlib import Path
import sys

from .model import digest
from .audit import load, require


def verify(work,out,spec):
    repo = Path(__file__).resolve().parents[3]
    sys.path.insert(0,str(repo))
    from research_lab.preflight import Requirement, assess
    protocol, log = load(spec), load(out/"qualification.json")
    require(log["spec_sha256"]==digest(spec) and
            protocol["plan_sha256"] == digest(repo/protocol["plan"]) and
            log["manifest"]==digest(work/"manifest.json"), "changed F619 plan or data")
    checks = [Requirement(**r) for kind in ("input","control","measurement") for r in protocol[kind]]
    results = {(r["metric"],r["group"]):(r["value"],r["count"]) for r in log["observations"]}
    decision = assess(protocol["claim"],checks,results)
    require(len(log["observations"])==len(results)==len(checks) and decision["passed"],
            ("failed F619 setup",decision))
    print("All",len(checks),"F619 gates passed")


if __name__ == "__main__":
    verify(*map(Path,sys.argv[1:]))
