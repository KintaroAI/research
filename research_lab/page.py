"""Render the proposal queue with links into a local research data tree."""
from html import escape
import os
from urllib.parse import quote

from .campaign import TOPICS, queue
from .runner import DATA, revision


def render(home):
    home.mkdir(parents=True, exist_ok=True)
    output = home / "index.html"
    if output.exists() and not output.read_text().startswith("<!doctype html><!-- research_lab -->"):
        raise FileExistsError("refusing to replace an unrelated index.html")
    items = queue()
    links = {}
    for ref in dict.fromkeys(r for item in items.values() for r in item["evidence"]):
        folder = DATA / TOPICS[ref[0]] / f"exp_{int(ref[1:]):05d}"
        pages = sorted([*folder.glob("comparison.html"), *folder.glob("001*/comparison.html")])
        if pages:
            url = quote(os.path.relpath(pages[0], home))
            links[ref] = f'<a href="{url}">{ref} ↗</a>'
        else:
            links[ref] = escape(ref)
    sections = []
    for i, (key, item) in enumerate(items.items(), 1):
        labels = " ".join(links[r] for r in item["evidence"])
        d = {k: escape(v) for k, v in item.items() if isinstance(v, str)}
        sections.append(f'''<article id="{key}"><small>0{i} &nbsp; / &nbsp; {d["track"]}</small>
        <h2>{d["title"]}</h2><p>{d["hypothesis"]}</p>
        <aside><b>Check first</b> {d["prerequisite"]}</aside>
        <details><summary>Test and stopping rule</summary><p>{d["test"]}</p>
        <p><b>Stop</b> {d["stop"]}</p><code>./lab queue {key}</code></details>
        <footer>{labels}</footer></article>''')
    html = '''<!doctype html><!-- research_lab --><html lang="en"><meta charset="utf-8">
<title>Reusable predictors · Lab queue</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{background:#f6f4ef;color:#19333b;font:16px/1.5 system-ui;max-width:1140px;margin:auto;padding:4vw}
h1{font:clamp(2.4rem,6vw,4.6rem)/1 Georgia;margin:15px 0}h2{font:1.8rem/1.15 Georgia;margin:12px 0}
small{color:#066a5d;text-transform:uppercase;letter-spacing:.12em;font-weight:bold}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,455px),1fr));gap:18px;margin-top:30px}
article{padding:clamp(16px,3vw,29px);background:#fffefa;border:1px solid #d8d7ce;border-radius:8px}
article:first-child{border-top:4px solid #097661}aside{background:#eaf2ed;padding:14px;border-radius:4px}
b{color:#11695d}details{margin:20px 0}summary{cursor:pointer;font-weight:600}
footer{border-top:1px solid #e3e2de;padding-top:14px}a{color:#006957;margin-right:8px}
header p{max-width:74ch;font-size:1.1rem}code{overflow-wrap:anywhere}
</style><header><small>Research lab &nbsp; / &nbsp; REVISION</small>
<h1>Reusable predictors</h1>
<p>Ranked proposals for learning a new skill without losing access to old ones.
Each study starts by checking that its inputs and controls can answer the question.
Expand a study for its decision rule. The links open earlier evidence.</p>
</header><main>'''.replace("REVISION", revision()[:8])
    tmp = output.with_suffix(".tmp")
    tmp.write_text(html + ''.join(sections) + '</main></html>\n')
    tmp.replace(output)
    return output
