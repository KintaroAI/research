"""Descriptive cross-check against the archived scans, outside the primary test."""
from pathlib import Path
import sys

from e5_memory.audit import log, require, save
from e5_memory.model import digest

SCAN = [
    ("long","exp_00618/001_octets/public/queries.jsonl","long_scan",
     "efa7fa2658da72c0a29fa39ba55c78a5cb0bc3f081fb270d392987c2ba916171",392,133692),
    ("short","exp_00615/001_short/scan/public/queries.jsonl","flat",
     "43391a47e63e8e8ff4adf06e2416271a612f0f0b25dfdcaad72b4e2263c43b6d",407,503731),
]


def compare(base, out):
    current = {v["case"]: v for v in log(out/"open/public.jsonl") if v["dataset"]=="longmemeval"}
    results = {}
    for name, path, module, sha, all4, reads in SCAN:
        require(digest(base/path)==sha, name)
        prior = {v["case"]: v for v in log(base/path) if v["dataset"]=="longmemeval"
                 and v["system"].endswith("/"+module+".py")}
        require(len(prior)==500 and set(current)==set(prior) and
                sum(v["reads"] for v in prior.values())==reads and
                all(old["support"]==current[i]["common"]["support"] and
                    old["at"]==current[i]["common"]["at"] for i,old in prior.items()),
                "unmatched histories")
        hits = {i for i,v in prior.items() if v["scores"].get("all")}
        require(len(hits)==all4, "reference denominator")
        results[name] = {}
        for arm in ("A","Early","Late"):
            new = {i for i,v in current.items() if v["arms"][arm]["scores"].get("all")}
            results[name][arm] = dict(kept=len(hits&new), gained=sorted(new-hits), lost=sorted(hits-new))
            print(name,arm,len(hits&new),"gained",len(new-hits),"lost",len(hits-new))
    save(out/"overlap.json",results)


if __name__=="__main__":
    compare(*map(Path,sys.argv[1:]))
