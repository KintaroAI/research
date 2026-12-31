"""Independent checks on F592 first-token and slot readouts."""
from collections import defaultdict
import json
from pathlib import Path
import sys

from memory_audit import audit, check
from memory_bridge_audit import ARMS,check_derived

def check_gaps(raw, solution):
    for role in ("left","right"):
        for task in ("paraphrase","reorder"):
            cells=[x for x in raw if (x["role"],x["objective"])==(role,task)]
            report=solution[role][task]
            check(len(cells)==len({x["source"] for x in cells})==report["n"], "geometry coverage")
            for name in ("writer","adapter","bag"):
                count=ties=0
                wins=defaultdict(list)
                for row in cells:
                    vals=row[name]
                    check(vals["same"]-vals["swapped"]==vals["gap"],"margin")
                    win=vals["same"]>vals["swapped"]
                    count+=win
                    ties+=vals["same"]==vals["swapped"]
                    wins[tuple(sorted((row["same"],row["swapped"])))].append(win)
                check(all(len(pair)==2 for pair in wins.values()),"missing assignment")
                check(sum(map(all,wins.values()))==report[name]["paired"],"geometry pairs")
                check(count==report[name]["correct"] and ties==report[name]["ties"],"geometry matches")
                if name=="bag":
                    check(ties==len(cells),"unordered lexical clue")


def verify(out):
    audit(out,ARMS+("plain","snap","compact"),("inverse",))
    rows=[json.loads(x) for x in (out/"rows.jsonl").read_text().splitlines()]
    results=json.loads((out/"results.json").read_text())["inverse"]
    verdict=check_derived(rows,results)
    check_gaps(json.loads((out/"geometry.json").read_text()),results["geometry"])
    for role,record in json.loads((out/"slots.json").read_text()).items():
        positions=[0]*4
        exact=0
        repeated={}
        for r,a,t in zip(rows,record["actual"],record["target"],strict=True):
            check(len(a)==len(t)==4,"missing slot")
            check(repeated.setdefault(r[role],(a,t))==(a,t),"changing independent readout")
            exact+=a==t
            for i in range(4):
                positions[i]+=a[i]==t[i]
        check(positions==results["lexical"][role]["slots"],"slot accuracy")
        check(exact==results["lexical"][role]["records"],"exact count")
    print("PASS independent answer, position, assignment and geometry recount. Decision",verdict)


if __name__=="__main__":
    verify(Path(sys.argv[1]))
