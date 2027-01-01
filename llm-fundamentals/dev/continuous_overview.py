"""Publish offline reports, the seven existing replays and a portable local command.

Run from this repository with markdown-it-py installed in the system Python.
The notebook and the resulting HTML files do not need markdown-it-py.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re
import shutil
import tempfile
import zipfile

from markdown_it import MarkdownIt


DEV = Path(__file__).resolve().parent
ROOT = DEV.parents[1]
EXP = {n:next(DEV.parent.glob(f"{n:05d}-*")) for n in range(603,611)}
VIEW = {603:"transfers",604:"choices",605:"display",607:"questions",608:"reading",
        609:"notes",610:"pickup"}
MODULES = ("reading_cli reading_demo reading_integrity reading_context reading_timeline reading_book reading_collection "
           "reading_cases reading_index reading_clues reading_assist reading_likelihood reading_notes "
           "reading_gpu memory_reader memory_metrics memory_fetch memory_boxes").split()


def render(filename, title, body):
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>{escape(title)} · Memory lab</title><style>
body{{font:17px/1.58 system-ui,sans-serif;background:#f6f5ee;color:#16323b;overflow-wrap:anywhere;margin:auto;max-width:900px;padding:20px 4vw 65px}}
nav{{padding-bottom:12px;border-bottom:1px solid #c4d6d1}}h1,h2,h3{{font-family:Georgia,serif;font-weight:normal;line-height:1.15;margin:1.3em 0 .55em}}
h1{{font-size:clamp(30px,5vw,48px)}}h2{{font-size:29px}}h3{{font-size:23px}}a{{color:#006251}}
table{{font-size:.9em;white-space:nowrap;display:block;max-width:100%;overflow-x:auto;border-collapse:collapse}}
th,td{{padding:7px 10px;border-bottom:1px solid #cedbd4}}th{{background:#e2efe9}}code{{font-size:.92em;color:#1f5851}}
pre{{background:white;padding:14px;border:1px solid #cedbd4;white-space:pre-wrap;border-radius:8px}}li+li{{margin-top:7px}}
</style></head><body><nav><a href="index.html">All studies</a> · <a href="guide.html">Notebook guide</a> · <a href="pickup.html">Explore stories</a></nav>
<main>{body}</main></body></html>"""
    filename.write_text(doc,encoding="utf-8")


def reports(folder):
    paths = {p/"README.md":f"F{i}.html" for i,p in EXP.items()}
    paths[ROOT/"CONTINUOUS_MEMORY.md"] = "guide.html"
    paths[EXP[610]/"LIVE.md"] = "live.html"
    for f in paths.copy():
        if not f.is_file():
            raise ValueError(f)
    for f in sorted((DEV.parent/"tasks").glob("0059[1-8]-memory-*.md")):
        paths[f] = f.stem+".html"
    for src,html in paths.items():
        md = MarkdownIt("commonmark", {"html":False}).enable("table")
        source = src.read_text()
        tokens = md.parse(source)
        for i,t in enumerate(tokens):
            if t.type=="heading_open":
                slug = re.sub(r"[^\w\- ]","",tokens[i+1].content.lower()).strip().replace(" ","-")
                t.attrSet("id",slug)
            if not t.children:
                continue
            for child in t.children:
                if child.type!="link_open":
                    continue
                href = child.attrGet("href")
                if not href or href.startswith(("https:","http:","#")):
                    continue
                name,sep,fragment = href.partition("#")
                path = (src.parent/name).resolve()
                if path.is_relative_to(ROOT) and path.is_dir():
                    path /= "README.md"
                if path in paths:
                    link = paths[path]+sep+fragment
                elif "/2027-01-01-continuous/" in name and Path(name).name in (
                        {"index.html"}|{key+".html" for key in VIEW.values()}):
                    link = Path(name).name+sep+fragment
                elif path.is_relative_to(ROOT):
                    if not path.is_file():
                        raise ValueError((src,name))
                    link = "https://github.com/KintaroAI/research/blob/exp/00610/"+path.relative_to(ROOT).as_posix()+sep+fragment
                else:
                    # Results folders are local to the machine. Do not promise a portable copy.
                    link = "index.html#files"
                child.attrSet("href",link)
        title = next((tokens[i+1].content for i,t in enumerate(tokens)
                      if t.type=="heading_open" and t.tag=="h1"),src.stem)
        if src.parent.name=="tasks":
            title = "Plan · "+title
        render(folder/html,title,md.renderer.render(tokens,md.options,{}))
    return list(paths.values())


def writezip(output, files, folder):
    with zipfile.ZipFile(output,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for rel in sorted(files):
            info = zipfile.ZipInfo("continuous-memory/"+rel,(2027,1,1,0,0,0))
            info.external_attr = (0o100755 if rel=="memory" else 0o100644)<<16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info,(folder/rel).read_bytes())


def replay_examples(root):
    """Pair the two live notebooks at their shared cutoff, including misses."""
    def read(name):
        with (root/(name+".jsonl")).open() as f:
            for line in f:
                yield json.loads(line)
    checks = json.loads((root/"restore/checked.json").read_text())
    ids = [r["i"] for r in checks["changes"]]
    assert len(ids)==checks["counts"]["changed_decision"]==8
    qs = {q["i"]:q for q in read("queries") if q["i"] in ids}
    sides = [{r["i"]:r["output"] for r in read(file)
              if r["stage"]=="early" and r["i"] in ids} for file in ("live/live","restore/saved/live")]
    sources = {sides[k][i]["passages"][0]["stamp"] for k in (0,1) for i in ids}
    sources.update(q["stamp"]+16 for q in qs.values())
    index = {i+16:item["masked"] for i,item in enumerate(read("index"),1) if i+16 in sources}
    keep = set(index.values())
    notes = {i:r["text"] for i,r in enumerate(read("notes")) if i in keep}
    changed = {r["passage"]+16:r for r in read("writer/changed") if r["passage"]+16 in sources}
    pairs = {}
    for stamp in sources:
        original = notes[index[stamp]]
        edited = original
        if stamp in changed:
            assert changed[stamp]["reference"][1]==original
            edited = changed[stamp]["live"][1]
        pairs[stamp] = [original,edited]

    def decision(y):
        assert y["at"]==16400
        stamp = y["passages"][0]["stamp"]
        ranking = {z["stamp"]:pos for pos,z in enumerate(y["ranking"],1)}
        assert ranking[stamp]<=4
        return dict(id=stamp,answer=y["answer"],fact=y["follow"]["fact"],rank=ranking)
    cases = []
    for row in checks["changes"]:
        i = row["i"]
        q = qs[i]
        choices = [decision(side[i]) for side in sides]
        assert choices[0]["id"]==row["exported"] and choices[1]["id"]==row["incremental"]
        assert q["stamp"]+16==row["truth"]
        cases.append(dict(i=i,cue=q["cue"],base=q["base"],truth=row["truth"],choices=choices,
                          name=q["pair"][q["base"]],count=row["changed_inputs"]))
    return dict(cases=cases,notes=pairs,counts=checks["counts"])


def timeline_example():
    """Replay a real temporary CPU notebook at every cutoff, including the missing fact."""
    from reading_context import context
    from reading_demo import example
    from reading_index import Library
    from reading_timeline import Notebook

    with tempfile.TemporaryDirectory() as folder:
        demo = example(folder)
        with Library(Path(folder)/"example.db") as db:
            book = Notebook(db)
            stamp = book.record("Lily","city","Oslo",if_at=6)
            assert stamp==7
            rows = book.timeline()["timeline"]
            states = []
            for row in rows:
                at = row["stamp"]
                response = context(book,demo["cue"],demo["question"],at=at,label="reading",
                                   mode="book",include=[("Lily","city")])
                packet = response["context"]
                assert response["passages"][0]["stamp"]==1
                if at==1:
                    assert packet==demo["missing"]["context"]
                else:
                    assert packet["sources"]==[1,2 if at<=5 else at]
                states.append(packet)
            assert states[4]==demo["before"]["context"] and states[5]==demo["after"]["context"]
            return dict(events=rows,states=states,question=demo["question"],cue=demo["cue"])


def overview(out, dest):
    from pickup_diagnostics import summarize

    dest.mkdir(parents=True,exist_ok=True)
    pages = [k+".html" for k in VIEW.values()]
    for name in pages:
        if not (dest/name).is_file():
            raise FileNotFoundError("build the associated experiment replay first: "+name)
    scores = json.loads((out/"run/scores.json").read_text())
    audit = summarize(out/"run")
    saved = out/"run/diagnostics-v2.json"
    if saved.is_file() and json.loads(saved.read_text()) != json.loads(json.dumps(audit)):
        raise ValueError("F610 diagnostics disagree with the saved results")
    assert scores["groups"]["final/hint"]["n"]==384
    data = dict(ranks=scores["ranking"],groups=scores["groups"],direct=scores["direct"],
                writing=audit["writing"],base=audit["base"],replay=replay_examples(out/"run"),
                notebook=timeline_example())
    template = Path(__file__).with_suffix(".html").read_text()
    page = template.replace("%%DATA%%",json.dumps(data,separators=(",",":")).replace("<",r"\u003c"))
    (dest/"index.html").write_text(page)
    pages.extend(reports(dest))
    pages.append("index.html")
    temporary = tempfile.TemporaryDirectory()
    package = Path(temporary.name)
    (package/"llm-fundamentals/dev").mkdir(parents=True,exist_ok=True)
    sources = ["memory"]+[f"llm-fundamentals/dev/{n}.py" for n in MODULES]
    for path in sources:
        shutil.copy2(ROOT/path,package/path)
    (package/"START.txt").write_text("""Open index.html for the interactive studies and the notebook guide.
From a terminal here run python3 llm-fundamentals/dev/reading_cli.py --demo
or on Linux run ./memory --demo. Python 3.11 or newer is recommended.
The CPU demo uses a fresh temporary notebook. Other notebooks are local,
unencrypted SQLite files. Only use trusted data and make backups.
The seven interactive pages use recorded results. No GPU or server is needed.
Code links in reports open the repository online. The full corpus, measured
databases and neural model are separate. See F610 and tag exp/00610 for
requirements and full reproduction. This download includes the notebook
command and modules, not the full research repository.
""")
    sources.append("START.txt")
    for name in pages:
        shutil.copyfile(dest/name,package/name)
    writezip(dest/"continuous-memory.zip",pages+sources,package)
    temporary.cleanup()
    paths = sorted(pages+["continuous-memory.zip"])
    (dest/"SHA256SUMS").write_text("".join(sha256((dest/x).read_bytes()).hexdigest()+"  "+x+"\n" for x in paths))
    print("Published",len(paths),"files at",dest,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("dest",type=Path)
    args = parser.parse_args()
    overview(args.out,args.dest)
