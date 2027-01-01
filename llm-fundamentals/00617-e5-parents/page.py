"""Build the offline F617 comparison from matched logs, without exposing the text."""
import json
import math
from pathlib import Path
import runpy
import sys

SHARED = runpy.run_path(str(Path(__file__).resolve().parents[1]/"00615-e5-short/page.py"))
check = SHARED["check"]
METHODS = (("quad", "Direct E5"), ("mean", "Mean"), ("learned", "Transformer"))
ORDERS = (("time", "Time"), ("group", "Similarity"))


def curve(path):
    report = json.loads(path.read_text())
    epochs = report["epochs"]
    best = report["best_epoch"]
    check([e["epoch"] for e in epochs] == list(range(len(epochs))) and 0 < best < len(epochs),
          "missing training epoch")
    points = [e["valid"] for e in epochs]
    check(all(math.isfinite(n) and abs(n) <= 1.00001 for n in points), "unexpected cosine")
    check(points[best] == max(points[1:]), "selected epoch differs from best training checkpoint")
    series = {"Validation · both orders": points}
    for key, title in (("time", "Validation · time"), ("group", "Validation · similarity"),
                       ("rotated", "Validation · rotated targets"), ("train", "Training · batch average")):
        vals = [e.get(key) for e in epochs]
        if all(x is not None and math.isfinite(x) for x in vals):
            series[title] = vals
    return dict(series=series, best=best)


def audit(path, complete):
    report = json.loads(path.read_text())
    result = []
    for index, (arm, _) in enumerate(ORDERS):
        for j, method in enumerate(("direct", "mean", "learned")):
            i = 3 + 3*index + j
            record = report[arm.capitalize()][method]["primary"]
            check(record["all"] == complete["wins"][i], "mismatched summary")
            both = complete["both"][i][1+index]
            categories = {}
            for label, n in (("retained", both), ("lost", complete["wins"][1+index]-both)):
                counts = record["survival"][label]
                check(counts["n"] == n, "mismatched window sample")
                categories[label] = [n] + [counts[k] for k in ("upper", "best_upper", "visited", "best_visited")]
            direct = record["vs"]["direct"]
            check(direct["net"] == complete["wins"][i]-complete["wins"][3+3*index],
                  "mismatched direct comparison")
            result.append(dict(id=i, **categories, net=direct["net"], ci=direct["net_ci95"],
                               cosine=record["direct_cosine"], overlap=record["top_overlap"]))
    return result


def assemble(out, ref):
    paths = [(ref/"scan", "flat", "Flat scan")]
    paths += [(ref/"pairs", "pair_"+arm, label+" · pairs") for arm, label in ORDERS]
    paths += [(out, name+"_"+arm, label+" · "+method)
              for arm, label in ORDERS for name, method in METHODS]
    tasks, changes = [], {}
    for panel in ("public", "fixed", "copy", "local"):
        systems = [SHARED["read"](folder, panel, name) for folder, name, _ in paths]
        sig, first, questions, _ = systems[0]
        check(all((s == sig and q == questions and r.keys() == first.keys())
                  for s, r, q, _ in systems), f"unmatched queries or reader on {panel}")
        for group, baseline in first.items():
            name, size = group
            n, eligible = baseline["queries"], baseline["scores"]["all"]["n"]
            label = SHARED["TITLES"][name] + (f" · {size:,} records" if size != "mixed" else "")
            if panel == "copy":
                label += " · copy reader"
            rows = []
            for _, stats, _, wins in systems:
                r = stats[group]
                score = r["scores"]
                check(n == r["queries"] and eligible == score["all"]["n"] == score["any"]["n"]
                      and baseline["too_many_sources"] == r["too_many_sources"], label)
                if name == "longmemeval":
                    check(score["all"]["total"] == len(wins), "aggregate disagreement")
                rows.append(dict(all=score["all"]["total"], any=score["any"]["total"],
                                 copy=score["em_all"]["total"] if panel == "copy" else None,
                                 reads=r["reads"]["total"], p50=r["p50_ms"], p95=r["p95_ms"],
                                 write=r["write_ms"]/r["cases"], bytes=r["returned_bytes"]["mean"]))
            tasks.append(dict(label=label, rows=rows, queries=n, eligible=eligible,
                              over=baseline["too_many_sources"], copy=panel == "copy"))
            if name != "longmemeval":
                continue
            sizes = {k:len(v[0]) for k,v in questions.items() if k[:2] == group and v[0]}
            check((len(sizes), eligible, n) == (470, 470, 500), "LongMemEval coverage")
            for limit in ("all", "multi", 1, 2, 3, 4, "over"):
                selected = {k for k,m in sizes.items() if limit in ("all", m)
                            or (limit == "multi" and m > 1) or (limit == "over" and m > 4)}
                hits = [win & selected for _,_,_,win in systems]
                changes[limit] = dict(n=len(selected), wins=[len(w) for w in hits],
                                      both=[[len(b & w) for b in hits] for w in hits])
    tasks.sort(key=lambda t: not t["label"].startswith("LongMemEval"))
    check(len(tasks) == 25 and changes, "incomplete panel")
    return dict(tasks=tasks, changes=changes, names=[row[2] for row in paths],
                curve=curve(out/"training.json"), audit=audit(out/"summary.json", changes["all"]))


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>F617 · Recursive summaries</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f6f0;color:#163c40;font:16px/1.5 system-ui,sans-serif}
main{max-width:1110px;margin:auto;padding:3rem 3vw 5rem}h1,h2{letter-spacing:-.045em;line-height:1.1}
h1{font-size:clamp(2rem,4.6vw,3.35rem);max-width:22ch;margin:.45em 0 .25em}
h2{font-size:clamp(1.5rem,3vw,2rem);margin:1.5em 0 .45em}p{max-width:83ch;margin:.5rem 0 1rem}
.tag{font-weight:700;letter-spacing:.12em;font-size:.76rem;color:#26766a}
.note,label{color:#476166;font-size:.91rem}.controls{display:flex;flex-wrap:wrap;gap:1em}
label{font-weight:650;display:grid;gap:.3em;max-width:100%;width:fit-content}
select{font:inherit;font-weight:500;background:white;min-width:0;max-width:100%;color:#163c40;
border:1px solid #98aaa4;padding:.55em;border-radius:.45em}select:focus-visible{outline:3px solid #d17137}
#cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.8rem}
article{border-radius:.8rem;padding:1.15rem;background:#113d42;color:white;font-variant-numeric:tabular-nums}
article b{font-size:1.12rem}article div{display:flex;align-items:baseline;gap:.4rem;color:#d7eae7;font-size:.9rem}
article span{margin-left:auto}article strong{font-size:1.55rem;color:#91f1d1}
.scroll{overflow:auto;background:white;border-radius:.7rem;margin:.6rem 0}
table{width:100%;font-variant-numeric:tabular-nums;border-spacing:0;white-space:nowrap;font-size:.91rem}
th,td{padding:.65em .75em;text-align:right;border-bottom:1px solid #e1ebe6}
th:first-child{text-align:left;position:sticky;left:0;background:white}
thead th,thead th:first-child{background:#dbe9e4}
tbody tr:nth-child(3n+1):not(:first-child)>*{border-top:2px solid #cfdfda}
tr.ref th:first-child,tr.ref td{background:#ffefd3}
td.bar{font-weight:680;background:linear-gradient(90deg,#d0f2e7 var(--w),transparent var(--w))}
.pos{color:#006954}.neg{color:#a53515}
#plot{background:white;border-radius:.7rem;padding:.8rem}
svg{display:block;width:100%;height:208px;font:12px system-ui;fill:#496368}
#curve-label{margin:.3rem 0;text-align:center;font-weight:600}
@media(max-width:760px){#cards{grid-template-columns:1fr}article{padding:.9rem 1rem}
article div{display:inline-flex;margin-right:1em}article strong{font-size:1.2rem}
article b{display:block}main{padding:1.5rem 4vw 3rem}table{font-size:.81rem}.controls label{width:100%}}
</style>
<main>
<div class="tag">F617 &nbsp; / &nbsp; ASSOCIATIVE MEMORY</div>
<h1>Can two summaries replace four passages?</h1>
<p>Direct E5 reads the original windows together. The mean and the small Transformer see only
the two pair vectors. Each method opens up to 16 groups, then eight pairs, returning up to four
distinct records. Time groups windows by arrival. Similarity groups them by embedding.</p>
<p><b>LongMemEval S</b> · Complete retrievals across 470 questions with supporting evidence</p>
<div id="cards"></div>
<p class="note">Each success requires all relevant sessions in the first four results. The 14 questions
needing more than four count as misses. The 30 questions without annotated evidence contribute
to cost and group diagnostics.</p>
<h2>Which successes survive?</h2>
<div class="controls">
<label>Compare against<select id="base"></select></label>
<label>Required sessions<select id="subset"><option value="all">All eligible</option>
<option value="multi">Two or more</option><option value="1">One</option>
<option value="2">Two</option><option value="3">Three</option><option value="4">Four</option>
<option value="over">More than four</option></select></label>
</div>
<p class="note" id="where" aria-live="polite"></p>
<div class="scroll" role="region" aria-label="Matched retrieval changes" tabindex="0">
<table><thead><tr><th>Search</th><th>Complete</th><th>Kept</th><th>Gained</th><th>Lost</th>
<th>Net</th><th>Retention</th></tr></thead><tbody id="paired"></tbody></table></div>
<p class="note">Kept and lost divide baseline successes. Gained counts newly complete questions.
Retention is the fraction of baseline successes kept. Dashes indicate an empty denominator.
The scan and pairs reuse the short-window F615 reference.</p>
<h2>Matching the direct parent</h2>
<p>Compare each method with direct E5 in the same order.
A similar vector can still open a different set of groups.</p>
<div class="scroll" role="region" aria-label="Within-order contrasts" tabindex="0">
<table><thead><tr><th>Search</th><th>Parent cosine</th><th>Group overlap</th><th>Net complete</th>
<th>95% interval</th></tr></thead><tbody id="contrast"></tbody></table></div>
<p class="note">Cosine compares parent embeddings. Overlap measures shared selections among the top 16
groups. Both measures use all 500 questions. The 95% bootstrap interval describes uncertainty in
the paired change in complete retrievals across the 470 eligible questions.</p>
<h2>Which windows remain available?</h2>
<label>Two-level successes<select id="survival"><option value="lost">Lost after adding a level</option>
<option value="retained">Kept after adding a level</option></select></label>
<p>For each order, start with its own F615 pair successes. Count questions where every required
session survives, then ask whether each still has its strongest previously opened window.</p>
<div class="scroll" role="region" aria-label="Source and window survival" tabindex="0">
<table><thead><tr><th>Search</th><th>Questions</th><th>Groups · sessions</th>
<th>Groups · best</th><th>Pairs · sessions</th><th>Pairs · best</th></tr></thead>
<tbody id="windows"></tbody></table></div>
<p class="note">The best window is the highest-scoring one previously exposed for that session.
These counts track availability before ranking. Later ranking can still select another source.</p>
<h2>Retrieval and cost by task</h2>
<label>Benchmark<select id="task"></select></label>
<p id="info" class="note" aria-live="polite"></p>
<div class="scroll" role="region" aria-label="Benchmark results" tabindex="0"><table id="metrics"></table></div>
<p>All requires every annotated source. Any requires at least one. Only the MQAR copy reader checks
an answer. Copy requires the exact value together with its evidence.</p>
<p class="note">Comparisons count all vectors scored, including summaries. Query p50 and p95 use
cached passage and question vectors and include the reader on the copy panel. Write time averages
over histories and includes index construction. Bytes count average original text returned.
Offline E5 encoding and training are excluded. The fixed NoLiMa panel isolates the target.
Host wording varies with archive size.</p>
<h2>Learning on TinyStories</h2>
<p>Validation cosine measures how closely the Transformer reproduced direct E5 parent vectors on
held-out stories. Epoch zero starts from the mean. Selection used the story validation score
before testing retrieval.</p>
<label>Mean cosine by epoch<select id="series"></select></label>
<div id="plot"><svg id="curve" role="img" aria-label="Mean cosine by epoch"></svg>
<p id="curve-label"></p></div>
<p class="note">The vertical axis spans the observed values. The orange marker is the checkpoint selected on
both validation orders together. Rotating targets pairs predictions with a different story archive.</p>
<details><summary>Values for this curve</summary><div class="scroll">
<table><thead><tr><th>Epoch</th><th>Mean cosine</th></tr></thead><tbody id="epochs"></tbody></table></div></details>
<noscript>Enable JavaScript to view these offline results.</noscript>
</main>
<script>
const data=PAYLOAD
const id=s=>document.getElementById(s), fmt=x=>x.toLocaleString('en-US')
const pct=(x,n)=>n?(100*x/n).toFixed(1)+'%':'—', signed=x=>x>0?'+'+x:x
const bar=(x,n,label)=>'<td class="bar" style="--w:'+(n?100*x/n:0)+'%">'+label+'</td>'
const rows=(a,f)=>a.map(f).join(''), th=i=>'<th scope="row">'+data.names[i]+'</th>'
const all=data.changes.all
id('cards').innerHTML=rows(['Direct E5','Mean','Transformer'],(name,j)=>
 '<article><b>'+name+'</b>'+rows(['Time','Similarity'],(order,k)=>{
 const hit=all.wins[3+3*k+j]
 return '<div>'+order+'<span><strong>'+hit+'</strong> · '+pct(hit,all.n)+'</span></div>'
 })+'</article>')
data.names.forEach((name,i)=>id('base').add(new Option(name,i)))
id('base').value=6
function update(){
 const b=+id('base').value,c=data.changes[id('subset').value],ref=c.wins[b]
 id('where').textContent=c.n+' eligible questions · '+ref+' baseline successes'
 id('paired').innerHTML=rows(data.names,(_,i)=>{
  const kept=c.both[i][b],hit=c.wins[i]
  return '<tr class="'+(i===b?'ref':'')+'">'+th(i)+'<td>'+hit+'/'+c.n+'</td><td>'+kept+
   '</td><td class="pos">'+(hit-kept)+'</td><td class="neg">'+(ref-kept)+
   '</td><td>'+signed(hit-ref)+'</td>'+bar(kept,ref,pct(kept,ref))+'</tr>'
 })
}
id('base').onchange=id('subset').onchange=update
update()
id('contrast').innerHTML=rows(data.audit,r=>'<tr>'+th(r.id)+'<td>'+r.cosine.toFixed(5)+'</td><td>'+
 pct(r.overlap,1)+'</td><td>'+signed(r.net)+'</td><td>'+r.ci.map(x=>signed(+x.toFixed(2))).join(' to ')+'</td></tr>')
function survival(){
 id('windows').innerHTML=rows(data.audit,r=>'<tr>'+th(r.id)+
  rows(r[id('survival').value],x=>'<td>'+x+'</td>')+'</tr>')
}
id('survival').onchange=survival
survival()
data.tasks.forEach((t,i)=>id('task').add(new Option(t.label,i)))
function show(){
 const t=data.tasks[+id('task').value]
 id('info').textContent=fmt(t.eligible)+' eligible for retrieval · '+t.over+' over budget · '+
 fmt(t.queries)+' total queries charged'
 id('metrics').innerHTML='<thead><tr><th>Search</th><th>All</th><th>Any</th>'+
 (t.copy?'<th>Copy</th>':'')+'<th>Comparisons</th><th>p50 ms</th><th>p95 ms</th>'+
 '<th>Write ms</th><th>Bytes</th></tr></thead><tbody>'+rows(t.rows,(r,i)=>{
 const val=x=>fmt(x)+' · '+pct(x,t.eligible)
 return '<tr>'+th(i)+bar(r.all,t.eligible,val(r.all))+'<td>'+val(r.any)+'</td>'+
 (t.copy?'<td>'+val(r.copy)+'</td>':'')+'<td>'+fmt(r.reads)+'</td><td>'+r.p50.toFixed(3)+
 '</td><td>'+r.p95.toFixed(3)+'</td><td>'+r.write.toFixed(2)+'</td><td>'+fmt(Math.round(r.bytes))+'</td></tr>'
 })+'</tbody>'
}
id('task').onchange=show
show()
const {series,best}=data.curve
Object.keys(series).forEach(label=>id('series').add(new Option(label,label)))
function draw(){
const points=series[id('series').value]
id('curve-label').textContent='Epoch '+best+' · '+points[best].toFixed(6)+' mean cosine'
id('epochs').innerHTML=rows(points,(p,i)=>'<tr><th scope="row">'+i+(best===i?' · selected':'')+
 '</th><td>'+p.toFixed(6)+'</td></tr>')
 const svg=id('curve'),w=svg.clientWidth,high=Math.max(...points),low=Math.min(...points)
 const x=i=>68+(w-87)*i/(points.length-1),y=p=>20+150*(high-p)/(high-low||1)
 const ticks=high===low?[high]:[high,(high+low)/2,low]
 svg.innerHTML=rows(ticks,p=>'<path d="M65 '+y(p)+' H'+(w-15)+'" stroke="#cddedb"/>'+
  '<text x="1" y="'+(y(p)+4)+'">'+p.toFixed(6)+'</text>')+
  '<polyline fill="none" stroke="#157562" stroke-width="2.5" points="'+
  points.map((p,i)=>x(i)+','+y(p)).join(' ')+'"/>'+
  rows(points,(p,i)=>'<circle cx="'+x(i)+'" cy="'+y(p)+'" r="'+(i===best?5:3)+
   '" fill="'+(i===best?'#be5416':'#157562')+'"><title>Epoch '+i+' · '+p.toFixed(6)+'</title></circle>'+
   (i%Math.ceil(points.length*30/(w-87))===0?'<text text-anchor="middle" x="'+x(i)+'" y="196">'+i+'</text>':''))
}
id('series').onchange=draw
window.addEventListener('resize',draw)
draw()
</script></html>"""


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python page.py OUT REF")
    out, ref = map(Path, sys.argv[1:])
    payload = json.dumps(assemble(out, ref), separators=(",", ":"), allow_nan=False)
    (out/"index.html").write_text(PAGE.replace("PAYLOAD", payload), encoding="utf8")
