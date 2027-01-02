"""F649. Inspect the audited endpoint comparisons and frozen base traversals."""
from hashlib import sha256
import json
from pathlib import Path
import sys


def build(out,html=None):
    audit = json.loads((out/"audit.json").read_bytes())

    def read(name):
        raw = (out/name).read_bytes()
        if sha256(raw).hexdigest()!=audit["files"][name]:
            raise ValueError("changed "+name)
        return json.loads(raw)

    summary = read("summary.json")
    data = {}
    for graph in ("Cheap","Path"):
        group = summary[graph]
        row = data[graph] = {k:group[k] for k in ("vs_base","vs_shift","passed")}
        row["common"] = group["common"]["old"]
        row["orders"] = {}
        for label,p in group["placements"].items():
            diagnostic = read(f"{graph}/{label}/paths.json")
            cases = diagnostic.pop("rows")
            if diagnostic!=p["diagnosis"] or len(cases)!=580:
                raise ValueError("trace diagnosis")
            cost = p["cost"]
            if not (cost["matched"]["total"]==cost["Pending"]["stats"]["reads"]==
                    cost["Shift"]["stats"]["reads"]==934*1010 and
                    cost["Pending"]["at_cap"]==cost["Shift"]["at_cap"]==934 and
                    diagnostic["prefix"]["hits"]==p["old"]["Base"]["kept"] and
                    diagnostic["pending"]["hits"]==p["old"]["MatchPending"]["kept"]==
                    p["old"]["Pending"]["kept"]):
                raise ValueError("matched budget or outcomes")
            examples = []
            for r in cases:
                if r["outcome"]=="retained":
                    continue
                item = {k:r[k] for k in ("i","target","outcome")}
                for stage in ("prefix","pending"):
                    item[stage] = {k:r[stage][k] for k in ("reason","reads","predecessors")}
                item["recovery"] = r.get("recovery")
                examples.append(item)
            row["orders"][label] = dict(old=p["old"],cost=p["cost"],paths=diagnostic,examples=examples)
    text = json.dumps(data,separators=(",",":"),allow_nan=False).replace("<",r"\u003c")
    (html or out/"index.html").write_text(PAGE.replace("__RESULTS__",text),encoding="utf-8")


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>F649 · A second chance for unexpanded neighbors</title>
<style>
*{box-sizing:border-box}
:root{--ink:#142e35;--teal:#006b68;--russet:#a44222;--edge:#d4dfdb;--soft:#53676b}
body{max-width:1120px;margin:auto;padding:clamp(14px,3vw,38px);background:#f5f5ee;color:var(--ink);
font:15px/1.48 system-ui,sans-serif;font-variant-numeric:tabular-nums}
header,.line{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px}
header{border-top:3px solid var(--ink);padding-top:10px;letter-spacing:.1em;color:var(--soft);font:700 12px monospace}
h1{font:500 clamp(31px,4vw,45px)/1.1 Georgia,serif;letter-spacing:-.035em;margin:24px 0 10px}
p{max-width:86ch;margin:8px 0 16px}
h2{font-size:19px;letter-spacing:-.025em;margin:0}
h3{font-size:16px;margin:0}
article,section{border:1px solid var(--edge);background:#fffefa;border-radius:12px;padding:clamp(12px,2vw,20px);min-width:0}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:15px;margin:15px 0}
label,small,footer,.sub{font-size:13px;color:var(--soft)}
select,button{background:white;color:var(--ink);border:1px solid #93a4a3;border-radius:6px;
font:600 14px system-ui;cursor:pointer;padding:7px;max-width:100%}
select{margin-left:6px}
button{border-color:transparent;background:none;color:var(--teal);text-decoration:underline;text-underline-offset:3px}
button[aria-pressed=true]{background:var(--teal);color:white;text-decoration:none}
table{border-collapse:collapse;text-align:right;width:100%;font-size:14px;margin:12px 0}
td,th{padding:7px 5px;border-bottom:1px solid var(--edge)}
td:first-child,th:first-child{text-align:left}thead th{font-size:13px}
tfoot{font-weight:750}#orders tbody tr{cursor:pointer}
#orders tr.active,#orders tbody tr:hover{background:#e8f3ef}
.good{color:var(--teal);font-weight:700}.bad{color:var(--russet);font-weight:700}
.gain{display:inline-block;width:62px;height:8px;background:var(--teal);margin-right:9px;border-radius:2px}
#inference{display:grid;grid-template-columns:1fr 1fr;gap:16px}
#inference div{border-left:3px solid var(--edge);padding:0 10px}
#inference b,#inference small{display:block}
#inference strong{font:600 23px system-ui;letter-spacing:-.03em}
#detail{margin-top:18px}#orderNote{margin:0}
.track{display:flex;height:13px;border-radius:3px;overflow:hidden;margin:8px 0;background:#dfe9e7}
.track i{background:#658386}.track b{background:#03736d}
#inspect{padding:12px;margin-top:10px;background:#edf4f1;border-radius:6px}
footer{margin:18px 0}
@media(max-width:810px){.grid{grid-template-columns:1fr}.gain{display:none}}
@media(max-width:550px){body{font-size:14px}header{font-size:11px}.line{align-items:flex-start}
select{margin:5px 0 0;width:100%}label{width:100%}td,th{padding:6px 2px}thead th{font-size:11px}
table,button{font-size:13px}button{padding:7px 5px}#inference{grid-template-columns:1fr}
#orders tbody th{width:27%}#orders th:not(:first-child){width:18%}}
</style></head><body>
<header><span>F649 &nbsp; / &nbsp; GRAPH SEARCH</span><span>131,072 PASSAGES</span></header>
<h1>What happens if the search keeps going?</h1>
<p>Baseline keeps its best 32 neighbors, even after exploring them. A second queue frees each place
as soon as a neighbor is explored. Once baseline stops, the search can spend its remaining budget
on the nearest waiting neighbor or the one in the middle.</p>
<article>
<div class="line"><h2>Earlier hits retained out of 580</h2>
<label>Graph<select id="graph"><option value="Cheap">Original build · F640</option>
<option value="Path">Two-step links · F642</option></select></label></div>
<p class="sub">These 580 older requests succeeded in an exhaustive search. Each target must return
in the first four. The nearest policy needs at least 522 hits in each order. Select an order to inspect it.</p>
<table id="orders"><thead><tr><th>Arrival order</th><th>Baseline</th><th>Nearest</th><th>Middle</th><th>Nearest − baseline</th></tr></thead>
<tbody></tbody><tfoot></tfoot></table>
<div id="inference"></div>
<p id="finding"></p>
<small>Shared hits count the same requests retained in all four orders. Intervals use 20,000 paired
resamples of 43 source articles. Both lower bounds must exceed zero. Middle and nearest use
the same number of scores per query. Both graphs reuse the same data.</small>
</article>
<div id="detail" class="line"><h2 id="orderName"></h2><p class="sub" id="orderNote"></p></div>
<div class="grid">
<section><h3>How much extra work?</h3><p id="effort"></p><div class="track" aria-hidden="true"><i></i><b></b></div>
<small id="workkey"></small>
<table id="work"><thead><tr><th>All 934 queries</th><th>Baseline</th><th>Nearest</th></tr></thead><tbody></tbody></table>
<p id="build"></p><small>Scores count vector comparisons. Queue counts include experimental bookkeeping. These counts alone cannot establish a speedup.</small>
</section>
<section><h3>Where did the misses occur?</h3>
<p class="sub">A predecessor is a passage with a direct semantic link to the target. Each miss appears once,
at the furthest stage reached.</p>
<table id="loss"><thead><tr><th>Stage</th><th>Baseline</th><th>Nearest</th></tr></thead><tbody></tbody><tfoot></tfoot></table>
<p id="routes"></p>
</section></div>
<section><div class="line"><h2>Follow one request</h2><label>Query ID<select id="query"></select></label></div>
<div id="inspect" aria-live="polite"></div>
<small>Only requests missed by at least one of these two searches appear here. Passage numbers are local to the selected order.
Targets were joined after the search.</small></section>
<footer>One fixed endpoint and seed. The original build uses the F639 graph. F642 changes which link is
removed when the graph is full, aiming to preserve a two-step route. The original build is the primary comparison.</footer>
<script>
const data=__RESULTS__
const $=id=>document.getElementById(id),fmt=n=>n.toLocaleString('en-US')
const orders={original:'Original',last:'Last',shuffle:'Shuffle',half:'Half'}
const notes={original:'Older records arrive first.',last:'Older records arrive last.',
 shuffle:'All records are shuffled together.',half:'The shuffled order rotates by half the archive.'}
const stages={no_incoming:'No incoming semantic link',unseen:'No predecessor scored',rejected:'All rejected',
 purged:'Admitted, then displaced',queued_at_cap:'Still waiting at the cap',partial_at_cap:'Expansion cut short',
 target_read_omitted:'Target outside top four'}
const sign=n=>n>0?'+'+n:String(n)
let order='last'
const current=()=>data[$('graph').value]
const selected=()=>current().orders[order]
function pair(k,a,b){return '<tr><td>'+k+'</td><td>'+a+'</td><td>'+b+'</td></tr>'}
function compare(){
 const g=current(),c=g.common
 let rows=''
 for(const [k,p] of Object.entries(g.orders)){
  const b=p.old.Base.kept,n=p.old.Pending.kept,m=p.old.MatchShift.kept
  rows+='<tr data-order="'+k+'" class="'+(k===order?'active':'')+'"><th><button aria-pressed="'+(k===order)+'">'+orders[k]+'</button></th><td>'+b+
   '</td><td class="'+(n>=522?'good':'bad')+'">'+n+'</td><td>'+m+'</td><td><i class="gain" style="width:'+Math.abs(n-b)*4+'px"></i>'+sign(n-b)+'</td></tr>'
 }
 $('orders').tBodies[0].innerHTML=rows
 $('orders').tFoot.innerHTML='<tr><th>Shared</th><td>'+c.Base.kept+'</td><td>'+c.Pending.kept+'</td><td>'+c.MatchShift.kept+'</td><td>'+sign(c.Pending.kept-c.Base.kept)+'</td></tr>'
 const block=(label,v)=>'<div><b>'+label+'</b><strong class="'+(v.ci95[0]>0?'good':'bad')+'">'+sign((100*v.point).toFixed(2))+' percentage points</strong><small>95% interval from '+(100*v.ci95[0]).toFixed(2)+' to '+(100*v.ci95[1]).toFixed(2)+'</small></div>'
 $('inference').innerHTML=block('Shared · nearest vs baseline',g.vs_base)+block('Shared · nearest vs middle',g.vs_shift)
 $('finding').textContent='Nearest fell '+(522-g.orders.last.old.Pending.kept)+' short of 522 when older records arrived last. '+
  (g.vs_shift.ci95[0]>0?'Its advantage over middle cleared the interval test on this graph.':'The interval against middle includes zero, so the choice of priority remains uncertain.')
 detail()
}
function detail(){
 const p=selected(),c=p.cost,a=c.Base.stats,b=c.Pending.stats,h=p.paths
 $('orderName').textContent='Arrival order · '+orders[order]
 $('orderNote').textContent=notes[order]
 $('effort').textContent='Continuing added '+fmt(b.reads-a.reads)+' scores. Both priorities used all 1,010 scores per query.'
 $('workkey').textContent=fmt(a.reads)+' baseline + '+fmt(b.reads-a.reads)+' additional scores'
 document.querySelector('.track i').style.width=100*a.reads/b.reads+'%'
 document.querySelector('.track b').style.flex='1'
 $('work').tBodies[0].innerHTML=[['Scores','reads'],['Edges checked','edge_reads'],['Queue checks','queue_checks'],['Queue writes','queue_writes']].map(([k,j])=>pair(k,fmt(a[j]),fmt(b[j]))).join('')+
  pair('At the cap',c.Base.at_cap,c.Pending.at_cap)+pair('With build¹',fmt(c.Base.total),fmt(c.Pending.total))
 $('build').textContent='¹ Building this graph cost '+fmt(c.build)+' scores, shared by all policies.'
 $('loss').tBodies[0].innerHTML=Object.entries(stages).map(([k,s])=>pair(s,h.prefix.reasons[k],h.pending.reasons[k])).join('')
 $('loss').tFoot.innerHTML=pair('Total misses',h.prefix.misses,h.pending.misses)
 $('routes').textContent='Nearest recovered '+h.gained+' hits and lost '+h.lost+
  '. Of those recoveries, '+(h.recovery_seeds.purged||0)+' began with a displaced candidate and '+
  (h.recovery_seeds.rejected||0)+' with a rejected one. The last hop followed a semantic link in '+
  h.recovery_edges.semantic+' cases and an arrival-order link in '+h.recovery_edges.chain+'.'
 $('query').replaceChildren(...p.examples.map((e,i)=>new Option(e.i+' · '+(e.outcome==='gained'?'recovered':e.outcome==='lost'?'lost':'still missing'),i)))
 $('query').value=String(Math.max(0,p.examples.findIndex(e=>e.recovery)))
 inspect()
}
function inspect(){
 const e=selected().examples[+$('query').value],r=e.recovery
 const explain=s=>s.reason==='hit'?'Top four':stages[s.reason]
 $('inspect').innerHTML='<b>Target '+fmt(e.target)+' · '+explain(e.prefix)+' → '+explain(e.pending)+'</b>'+
  '<table><thead><tr><th>Search trace</th><th>Baseline</th><th>Nearest</th></tr></thead><tbody>'+pair('Scores',e.prefix.reads,e.pending.reads)+
  ['scored','admitted','expanded'].map(k=>pair('Predecessors '+k,e.prefix.predecessors[k],e.pending.predecessors[k])).join('')+'</tbody></table>'+
  (r?'The extra route started at passage '+fmt(r.seed)+', which baseline '+(r.prefix_status==='purged'?'admitted and then displaced':'rejected')+'. The route used '+r.semantic_edges+' semantic and '+r.chain_edges+' chronological links.':'The target has '+e.pending.predecessors.incoming+' incoming semantic links.')
}
$('orders').tBodies[0].onclick=e=>{
 const row=e.target.closest('tr')
 if(row){order=row.dataset.order;compare();document.querySelector('tr.active button').focus({preventScroll:true})}
}
$('graph').onchange=compare;$('query').onchange=inspect;compare()
</script></body></html>"""


if __name__=="__main__":
    if len(sys.argv) not in (2,3):
        sys.exit("usage: python page.py OUT [HTML]")
    build(*map(Path,sys.argv[1:]))
