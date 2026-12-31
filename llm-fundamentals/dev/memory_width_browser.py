"""Build the offline F600 attention explorer from the recorded probabilities."""
import json
from math import isclose
from pathlib import Path
import sys

VISIBLE = ("zero","positive","soft_positive","reverse","initial_positive","shifted")


def pack(rows,k):
    result = []
    for row in rows[:8*4*k]:
        a,b = row["a"],row["b"]
        i = (row["q"]-a)%k
        target = row["names"][(i+b)%k]
        ref = [row["order_a"].index(i),row["order_b"].index(i)]
        one = [[row["colors"][j],row["objects"][(j+a)%k]] for j in row["order_a"]]
        two = [[row["colors"][j],row["names"][(j+b)%k]] for j in row["order_b"]]
        view = dict(query=row["query"],x=row["x"],y=row["y"],target=target,ref=ref,
                    one=one,two=two,qwen=row["arms"]["teacher"]["answer"],
                    fixed=row["arms"]["fixed"]["answer"])
        for arm in VISIBLE:
            d = row["arms"][arm]
            p,mat,z = d["p"],d["attention"],d["y"]
            assert mat[ref[0]]==d["r"]
            assert all(isclose(sum(col),1,abs_tol=1e-6) for col in [p,z,*mat])
            for j in range(k):
                total = sum(p[t]*mat[t][j] for t in range(k))
                assert isclose(total,z[j],abs_tol=1e-6)
            answer = d["words"][z.index(max(z))] if z.count(max(z))==1 else None
            assert d["answer"]==answer
            view[arm] = [p,mat,z,d["words"],answer]
        result.append(view)
    assert len(result)==32*k
    return result


def build(data,page):
    out = data/"exp_00600/001_width"
    body = Path(__file__).with_suffix(".html").read_text()
    summary = json.loads((out/"results.json").read_text())
    greedy = json.loads((out/"greedy/results.json").read_text())
    for tag,cells in greedy.items():
        for n,scores in cells.items():
            arm = scores["soft_initial_greedy"]
            block = summary[tag][n]["scores"]
            block["greedy"] = dict(n=block["zero"]["n"],answers=arm["correct"],groups=arm["groups"])
    content = dict(summary=summary,traces={})
    for tag,values in summary.items():
        content["traces"][tag] = {}
        for k in values:
            rows = json.loads((out/f"{tag}-{k}.json").read_text())
            content["traces"][tag][k] = pack(rows,int(k))
    page.mkdir(parents=True,exist_ok=True)
    payload = json.dumps(content,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<",r"\u003c")
    destination = page/"width.html"
    destination.write_text(body.replace("__EXPERIMENT__",payload))
    print(destination,destination.stat().st_size,"bytes")


if __name__=="__main__":
    build(*map(Path,sys.argv[1:]))
