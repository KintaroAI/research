"""Build the offline F590–F594 counterfactual reader from recorded answers."""
import json
from pathlib import Path
import sys


def read(path):
    if path.suffix==".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines()]
    return json.loads(path.read_text())


def collect(data):
    root=lambda n,k:data/f"exp_{n:05d}"/("001_"+k)
    first=read(root(590,"reader")/"rows.jsonl")[1024:]
    assert len(first)==1024
    examples=[dict(objects=r["objects"],names=r["names"],colors=r["colors"],
                   a=r["order_a"],b=r["order_b"]) for r in first[::8]]
    trials={}
    def add(name,rows,arm,form="base",reverse=False):
        runs=[]
        success=[]
        for r,x in zip(first,rows,strict=True):
            assert all(r[k]==x[k] for k in ("left","right","q","gold","a","b","scene"))
            signal=x["arms"][arm]
            runs.append([*signal["logits"],signal["top"]])
            success.append(signal["logits"][r["gold"]]>signal["logits"][1-r["gold"]])
        groups=[all(success[i:i+8]) for i in range(0,1024,8)]
        trials[name]=dict(form=form,reverse=reverse,runs=runs,correct=sum(success),groups=sum(groups))
    add("F590 · English",first,"full")
    add("F590 · Compact text",first,"compact")
    for obj in ("joint","single"):
        add("F591 · "+obj.title(),read(root(591,"bridge")/obj/"rows.jsonl"),"learned")
    ground=read(root(592,"ground")/"rows.jsonl")
    for arm,title in (("learned","Four slots"),("plain","No punctuation"),("snap","Nearest word")):
        add("F592 · "+title,ground,arm)
    transfer=read(root(593,"transfer")/"rows.json")
    for key,title in (("verb_ab","New verbs"),("direct_ab","New syntax")):
        add("F593 · "+title,transfer,"forward."+key+".soft",key)
        add("F593 · "+title+" in English",transfer,"forward."+key+".text",key)
    add("F593 · Reverse",transfer,"reverse.base.soft",reverse=True)
    add("F593 · Reverse in English",transfer,"reverse.base.text",reverse=True)
    attention={}
    for obj in ("teacher","label","lexical"):
        folder=root(594,"objective")/obj
        rows=read(folder/"rows-590.json")
        att=read(folder/"attention.json")["590"]
        attention[obj]={r["source"]:r["clauses"] for items in att.values() for r in items}
        for form,title in (("base","Familiar"),("verb_ab","New verbs"),("direct_ab","New syntax")):
            add(f"F594 · {obj.title()} / {title}",rows,form+".soft",form)
        add(f"F594 · {obj.title()} / Reverse",rows,"reverse.soft",reverse=True)
    assert trials["F592 · Four slots"]["groups"]==76
    return dict(scenes=examples,trials=trials,attention=attention)


def build(data,out):
    panel=collect(data)
    template=Path(__file__).with_suffix(".html").read_text()
    raw=json.dumps(panel,ensure_ascii=False,separators=(",",":")).replace("</","<\\/")
    out.mkdir(exist_ok=True,parents=True)
    (out/"index.html").write_text(template.replace("/*EVIDENCE*/",raw))
    print("Saved",len(panel["trials"]),"matched conditions under",out)


if __name__=="__main__":
    build(Path(sys.argv[1]),Path(sys.argv[2]))
