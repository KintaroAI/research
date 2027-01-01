"""F607. Summarize confidence failures and count public prompt tokens from saved predictions."""
from collections import Counter
import json
from pathlib import Path
import re
import sys

from memory_concrete_text import unanimous


def details(rows):
    result={}
    for method in ("examples","concrete","literal"):
        c=Counter()
        errors=Counter()
        for r in rows:
            vote=r["decisions"][method]
            t=r["target"]
            p=unanimous(vote)
            m=r["model"].get(method,[])
            c.update(calls=len(m), tokens=sum(x["width"] for x in m),
                     outside=sum(x["raw"]!=(x["word"] or "") for x in m))
            kind="correct" if p==t else "error" if p else "uncertain"
            c[kind]+=1
            if t.endswith("-city"):
                prefix="explicit" if re.search(r"\bcity\b",r["text"],re.I) else "implicit"
                c[prefix+"_"+kind]+=1
            if kind=="error":
                errors[t+" → "+p]+=1
            if len(vote)==4:
                c.update(order=vote[0]!=vote[1] or vote[2]!=vote[3],
                         assignment=vote[0]!=vote[2] or vote[1]!=vote[3])
        result[method]=dict(counts=c,errors=errors)
    return result


if __name__=="__main__":
    root=Path(sys.argv[1])
    rows=list(map(json.loads,(root/"run/rows.jsonl").read_text().splitlines()))
    print(json.dumps({b:details([r for r in rows if r["bank"]==b])
                      for b in ("seen","fresh")},indent=2,ensure_ascii=False))
