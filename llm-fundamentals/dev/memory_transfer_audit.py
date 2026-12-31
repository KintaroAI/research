"""Independent recount of held-out transfer and best local alignment."""
import sys
from pathlib import Path
from collections import defaultdict
import json
import math

from memory_audit import verify_scene,check,by_order


def verify_scores(rows,arms):
    for i in range(0,len(rows),8):
        block=rows[i:i+8]
        verify_scene(block)
        for j,r in enumerate(block):
            c = r["colors"][r["q"]^r["b"]]
            thing=r["objects"][r["gold"]]
            check(f"The {c} box is with {r['names'][r['q']]}." in r["right"],"reverse owner")
            check(f"The {thing} is in the {c} box." in r["left"],"reverse object")
            check(set(r["arms"])==set(arms),"conditions")
            for direction in ("forward","reverse"):
                for role,bit in (("left",2),("right",1)):
                    check(r["arms"][direction+".fix_"+role] == block[j & ~bit]["arms"][direction+".base.soft"],
                          "erasure mismatch")
    for tag,s in arms.items():
        correct=[]
        top=0
        for r in rows:
            a=r["arms"][tag]
            k=r["gold"]
            check(all(math.isfinite(x) for x in a["logits"]),"nonfinite")
            correct.append(a["logits"][k]>a["logits"][1-k])
            top+=a["top"]==(" "+r["objects"][k] if tag.startswith("reverse.") else r["names"][k])
        check(sum(correct)==s["rows"] and top==s["unrestricted"],"answers")
        for size,field in ((4,"quarters"),(8,"groups")):
            check(sum(all(correct[j:j+size]) for j in range(0,len(rows),size))==s[field],field)
        check(by_order(rows,tag)==s["order"],"order")
        if ".fix_" in tag:
            check(s["rows"]<=len(rows)//2 and s["groups"]==0,"constant record")


def verify(out):
    get=lambda name:json.loads((out/(name+".json")).read_text())
    results=get("results")
    rows=get("rows")
    check(len(rows)==1024,"count")
    verify_scores(rows,results["arms"])
    matches=get("alignment")
    for role,methods in results["alignment"].items():
        for objective,data in methods.items():
            group=[r for r in matches if r["role"]==role and r["objective"]==objective]
            check(len(group)==data["n"]==len({r["source"] for r in group}),"geometry")
            for name in data.keys()-{"n","exact"}:
                count=ties=0
                pairs=defaultdict(list)
                for item in group:
                    value=item[name]
                    if name.endswith("_max"):
                        fixed=item[name.replace("_max","_aligned")]
                        for which in ("same","swapped"):
                            check(value[which]==max(fixed[which],value["reversed_"+which]),"maximum")
                    margin=value["same"]-value["swapped"]
                    check(margin==value["gap"],"margin")
                    pairs[tuple(sorted((item["same"],item["swapped"])))].append(margin>0)
                    ties+=margin==0
                    count+=margin>0
                check(all(len(x)==2 for x in pairs.values()),"unbalanced")
                check(sum(all(x) for x in pairs.values())==data[name]["paired"],"paired")
                check([count,ties]==[data[name]["correct"],data[name]["ties"]],"rank")
    for form,roles in results["writer"].items():
        for role,r in roles.items():
            items=[z for z in get("lexical") if z["form"]==form and z["role"]==role]
            check(len(items)==r["n"] and sum(z["exact"] for z in items)==r["exact"],"reconstruction")
    print("PASS both directions, controls, counts, maxima and paired assignments.")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
