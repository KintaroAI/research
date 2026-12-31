"""Verify each question, changed input and decision directly from saved predictions."""
import json
import sys
from pathlib import Path

from memory_audit import audit, by_order, check, verify_scene


ARMS = ("learned","erase_a","erase_b","swap_a","swap_b")


def check_derived(rows, scores, name="learned"):
    for i in range(0,len(rows),8):
        block = rows[i:i+8]
        verify_scene(block)
        for j,r in enumerate(block):
            for letter,bit in (("a",2),("b",1)):
                for op,k in (("swap",j^bit),("erase",j & ~bit)):
                    check(r["arms"][op+"_"+letter] == block[k]["arms"][name],
                          "unexpected record dependency")
    for arm in ARMS:
        check(by_order(rows,arm)==scores[arm]["order"], "clause order")
    won = scores[name]["groups"]
    opp = scores[name]["order"]["opposite"][2]
    points = (scores[name]["rows"] >= .70*1024 and won>=44 and opp>=13)
    positive = all(scores[arm]["gain"][1]>0 for arm in ("erase_a","erase_b"))
    return "pass" if points and positive else ("inconclusive" if points else "negative")


def check_components(out, rows, results):
    detail=json.loads((out/"components.json").read_text())
    for tag, answers in detail.items():
        kind = tag.removesuffix("_text")
        left = kind=="left"
        check(len(answers)==len(rows),"component count")
        paired = top = 0
        prompts = set()
        for r,p in zip(rows, answers):
            color = r["colors"][r["q"]^r["a"]]
            query = r["query"] if left else color
            choices = [c.title() for c in r["colors"]] if left else r["names"]
            answer = color.title() if left else r["names"][r["gold"]]
            check(p["choices"]==choices and p["query"]==query,"component choices")
            prompts.add((r[kind],query))
            k = choices.index(answer)
            paired += p["scores"][k]>p["scores"][1-k]
            top += p["top"]==answer
        check([paired,top]==[results[tag]["forced"],results[tag]["free"]],"component score")
        print(out.name,tag,len(prompts),"unique inputs",paired,top,"of",len(rows))


def verify(out):
    audit(out,ARMS,("inverse",))
    rows = [json.loads(r) for r in (out/"rows.jsonl").read_text().splitlines()]
    scores = json.loads((out/"results.json").read_text())["inverse"]
    verdict = check_derived(rows, scores)
    check_components(out,rows,scores)
    print("Passed independent checks",out.name,"experiment outcome",verdict)
    return [dict((k,v) for k,v in row.items() if k!="arms") for row in rows]


if __name__=="__main__":
    root = Path(sys.argv[1])
    check(verify(root/"joint")==verify(root/"single"),"comparison panel")
