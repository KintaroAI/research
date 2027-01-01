"""Review actual word decisions separately and price exact query reuse."""
from collections import Counter
import json
from pathlib import Path
import sys

from memory_program_text import OUTPUTS, TARGETS


def language(folder):
    rows=[json.loads(v) for v in (Path(folder)/"run/rows.jsonl").read_text().splitlines()]
    details={}
    for arm in ("definitions","examples"):
        def group(subset):
            counts=Counter()
            for r in subset:
                log=r["model"][arm]
                time, prop=r["target"].split("-")
                components=[OUTPUTS[j%2].get(d["word"]) for j,d in enumerate(log)]
                t,p,u,q=components
                counts.update(n=1, time=t==u==time, prop=p==q==prop,
                    both=t==u==time and p==q==prop,
                    tie=None in components,disagree=None not in components and (t!=u or p!=q),
                    restricted=sum((c["word"] or "") != c["raw"] for c in log),
                    tokens=sum(c["width"] for c in log))
            return counts
        by_item={r["item"]:group([s for s in rows if s["item"]==r["item"]])["tokens"]
                 for r in rows[:len({s["item"] for s in rows})]}
        details[arm]=dict(total=group(rows), by_target={t:group([r for r in rows if r["target"]==t]) for t in TARGETS},
                          positions=by_item)
    return details


def costs(details,folder):
    items=Counter()
    for line in (Path(folder)/"run/paths.jsonl").read_text().splitlines():
        row=json.loads(line)
        if row["condition"]=="valid":
            items[row["item"]]+=1
    for detail in details.values():
        detail["valid_positions_uncached"]=sum(detail["positions"][i]*n for i,n in items.items())
    return details


if __name__=="__main__":
    print(json.dumps(costs(language(sys.argv[1]),sys.argv[1]),indent=2))
