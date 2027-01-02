"""One local browser for the Jan 2 memory reports, protocols and interactive examples."""
from collections import Counter
from html import escape
import os
from pathlib import Path
import re
import sys

from markdown_it import MarkdownIt


ROOT = Path(__file__).resolve().parent.parent.parent.parent
CHOICES = ["Search budget","Growing trees","Summary training","Second sources",
           "Reading summaries","Similarity graphs","Extra lookups","Compression","Changing readers"]
VISUALS = {623:"001_budget",624:"002_disjoint",625:"001_latent",626:"001_links",629:"001_explicit",
           631:"001_graph",632:"001_dual",634:"001_codes",636:"001_drift",639:"001_cap",
           640:"001_placement",645:"001_expand",646:"001_acquire",648:"001_colors",649:"001_pending",
           651:"001_identity",654:"001_persist",656:"001_mixed",662:"001_cues",663:"001_six",666:"001_absent"}
START,END = 623,667


def render(text,available):
    """Keep the report text and tables local. Replace external references by their labels."""
    engine = MarkdownIt("commonmark",{"html":False}).enable("table")
    def link(m):
        name,path = m.groups()
        target = re.search(r"/00(\d{3})-[^/]+/README.md",path)
        if target and int(target[1]) in available:
            return "["+name+"](#F"+target[1]+")"
        return name
    text = re.sub(r"!?\[([^\]]+)\]\(([^)]+)\)",link,text)
    result = engine.render(text)
    if 'href="' in result:
        assert all(v.startswith("#F") for v in re.findall('href="([^"]*)"',result))
    assert "<img " not in result and "<script" not in result
    return result.replace("<table>",'<div class="scroll"><table>').replace("</table>","</table></div>")


def census(root):
    source = (root/"MEMORY_SIX_HOURS.md").read_text()
    category = {}
    for num,body in re.findall(r"^\| (\d) \| (.*)$",source,re.M):
        for n in re.findall(r"\[F(\d+)\]",body.split(" · ")[0]):
            if int(n) in category:
                raise ValueError(("repeated study",n))
            category[int(n)] = int(num)
    rows = re.findall(r"^\*\*\[F(\d+)\]\(([^)]+)\)\*\* · (.*)$",source,re.M)
    if list(range(START,END+1))!=[int(r[0]) for r in rows] or set(category)!=set(range(START,END+1)):
        raise ValueError("campaign table and report log disagree")
    return [(int(n),root/path,category[int(n)],lesson) for n,path,lesson in rows]


def build(base,target,root=ROOT):
    rows = census(root)
    topics = {n for n,_,_,_ in rows}
    cards = []
    for n,doc,cat,lesson in reversed(rows):
        source = doc.read_text()
        title,body = source.split("\n",1)
        title = re.sub(r"^# F\d+\s*[·–—-]?\s*","",title).strip()
        task = root/"llm-fundamentals/tasks"/(f"{n-12:05}-"+doc.parent.name.split("-",1)[1]+".md")
        contents = task.read_text()
        graph = ""
        if n in VISUALS:
            file = base/f"exp_{n:05}"/VISUALS[n]/"index.html"
            if not file.is_file():
                raise ValueError(file)
            graph = f'<a class="example" href="{escape(os.path.relpath(file,target.parent))}">Explore ↗</a>'
        # The original first-line navigation is replaced by embedded report and plan controls.
        body = re.sub(r"^\s*\[.*?\]\(.*?\).*?\n","",body,count=1)
        cards.append(f"""<article id="F{n}" data-topic="{cat}" data-has="{int(bool(graph))}">
<header><a href="#F{n}" class="id">F{n}</a><span>{CHOICES[cat-1]}</span>{graph}</header>
<h2>{escape(title)}</h2><p>{escape(lesson)}</p>
<details class="report"><summary>Read report</summary><div>{render(body,topics)}</div></details>
<details class="plan"><summary>Study plan</summary><div>{render(contents,topics)}</div></details>
</article>""")
    amounts = Counter(cat for _,_,cat,_ in rows)
    options = "".join(f'<option value="{i}">{name} ({amounts[i]})</option>' for i,name in enumerate(CHOICES,1))
    html = PAGE.replace("__OPTIONS__",options).replace("__CARDS__","\n".join(cards))
    assert html.count("<article ")==len(rows) and html.count('class="example"')==len(VISUALS)
    target.parent.mkdir(exist_ok=True,parents=True)
    target.write_text(html)
    print("Embedded",len(rows),"reports and protocols with",len(VISUALS),"local viewers in",target)


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Associative memory · 2 January 2027</title>
<style>
*{box-sizing:border-box}
:root{--ink:#152d34;--quiet:#435960;--green:#006657;--paper:#f5f6f0;--line:#ccd6d2}
body{font:16px/1.56 system-ui,sans-serif;margin:0;background:var(--paper);color:var(--ink)}
main{width:min(940px,94vw);margin:0 auto 60px}
a{color:var(--green);text-underline-offset:3px}
.bar,header,.filter{display:flex;gap:12px;align-items:center;flex-wrap:wrap}
.bar,header{font:650 12px/1.4 ui-monospace,monospace;text-transform:uppercase;letter-spacing:.06em}
.bar{border-top:4px solid var(--ink);justify-content:space-between;padding:14px 0;margin-top:24px}
h1{font:500 clamp(36px,5vw,60px)/1.07 Georgia,serif;letter-spacing:-.04em;margin:15px 0}
h2{font-size:1.23rem;line-height:1.26;letter-spacing:-.02em;margin:12px 0 5px}
p{margin:10px 0 15px}
.lead{max-width:78ch;color:var(--quiet)}
nav{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,235px),1fr));gap:10px;margin:24px 0}
nav a{display:block;text-decoration:none;border-radius:10px;background:#16463e;color:white;padding:16px 20px}
nav a:nth-child(2){background:#284761}nav a:nth-child(3){background:#693e30}
nav b{display:block;line-height:1.2;margin-bottom:9px}
nav span{font-size:14px;opacity:.91}
nav a:hover b{text-decoration:underline}
.filter{margin:20px 0 8px;gap:8px}
input,select,button{border:1px solid #81948c;border-radius:6px;padding:10px;background:white;color:var(--ink);font-size:15px}
input[type=search]{flex:2;min-width:160px}
button,summary,select,label{cursor:pointer} label{font-size:14px;padding:4px}
:focus-visible{outline:3px solid #df762c;outline-offset:2px}
#count{font-size:14px;color:var(--quiet)}
article{border:1px solid var(--line);border-radius:12px;background:#fffefa;padding:clamp(14px,3vw,25px);margin:14px 0;overflow-wrap:anywhere;scroll-margin:15px}
article:target{box-shadow:0 0 0 2px var(--green)}
header{color:var(--quiet)}.id{font-size:15px}
.example{margin-left:auto;padding:5px 9px;background:#e2eee6;border-radius:5px;text-decoration:none}
details{border-top:1px solid var(--line);padding:6px 0}
summary{font-weight:600;color:var(--green)}
details[open]>summary{margin-bottom:15px}
details h1{font:600 21px/1.3 system-ui,sans-serif;letter-spacing:-.01em}
details h2{margin-top:24px}
details h3{font-size:17px}
pre,.scroll{width:100%;overflow:auto}
pre{background:#eef1ec;padding:10px;font-size:13px}
table{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;min-width:65%}
th,td{padding:7px 10px;border:1px solid var(--line)}
th{background:#eef1ec}
aside{color:var(--quiet);font-size:14px}
@media(max-width:600px){.filter input[type=search],.filter select{width:100%;flex:none}nav{grid-template-columns:1fr}.bar{gap:4px}header{gap:8px;font-size:11px}}
</style></head>
<body><main>
<div class="bar"><span>Research notebook · 02 Jan 2027</span><span>F623–F667 · Open evaluations</span></div>
<h1>Associative memory</h1>
<p class="lead">What makes a past event useful now? These 45 studies separate finding likely sources, picking the one that fits, and answering from it. The experiments use different tasks and denominators. Compare methods within a report.</p>
<nav aria-label="Starting points">
<a href="#F662"><b>Find the right event ↘</b><span>See how two transfers mentioning Sarah differ in direction.</span></a>
<a href="#F663"><b>Inspect a compressed index ↘</b><span>Compare old memories across four arrival orders and three key sizes.</span></a>
<a href="#F666"><b>Remove a memory ↘</b><span>Compare the same question with and without a matching event.</span></a>
</nav>
<aside>Reports and study plans are embedded. Explore opens a companion file in the local data folder.</aside>
<div class="filter"><input id="search" type="search" placeholder="Search reports or enter F652" aria-label="Search">
<select id="topic" aria-label="Research question"><option value="">All nine questions</option>__OPTIONS__</select>
<label><input id="visual" type="checkbox"> With viewer</label>
<button type="button" id="clear">Reset</button>
</div>
<div id="count" role="status"></div>
<section>__CARDS__</section>
</main>
<script>
const by=id=>document.getElementById(id)
const rows=Array.from(document.querySelectorAll('article'))
const q=by('search'),t=by('topic'),v=by('visual')
const text=rows.map(a=>a.textContent.toLowerCase().replace(/\\s+/g,' '))
function filter(){
  const s=q.value.trim().toLowerCase()
  let total=0
  rows.forEach((a,i)=>{
    const matches=/^f[0-9]{3}$/.test(s)?s===a.id.toLowerCase():text[i].includes(s)
    a.hidden=!(matches&&(!t.value||a.dataset.topic===t.value)&&(!v.checked||a.dataset.has==='1'))
    if(!a.hidden)total+=1
  })
  by('count').textContent=total+' of '+rows.length+' studies · newest first'
}
function reset(){q.value='';t.value='';v.checked=false;filter()}
function jump(){
  const a=by(location.hash.slice(1))
  if(a&&a.tagName==='ARTICLE'){
    if(a.hidden)reset()
    a.querySelector('.report').open=true
    a.scrollIntoView()
  }
}
by('clear').onclick=()=>{reset();history.replaceState(null,'',location.pathname)}
q.oninput=t.onchange=v.onchange=filter
window.addEventListener('hashchange',jump)
document.addEventListener('click',event=>{
  const anchor=event.target.closest('a')
  if(anchor&&anchor.hash&&anchor.hash===location.hash)jump()
})
filter()
jump()
</script></body></html>
"""


if __name__=="__main__":
    if len(sys.argv)!=3:
        sys.exit("usage: python -m e5_memory.window_page DATA_ROOT INDEX_HTML")
    build(*map(Path,sys.argv[1:]))
