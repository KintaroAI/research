"""Offline F661/F663 graph comparison. Only the two final audit files are read."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys


F661 = "866e9e5f210c18b0ad49fa7be28fdf4432acbe8a1c9a3f15e193dcc9e260f1fd"
ORDERS = ("original","last","shuffle","half")
N, Q, OLD = 131072, 934, 638
SCAN = N*Q


def check(ok, where):
    if not ok:
        raise ValueError(where)


def verified(doc, seed, stride):
    """Recount membership, the loss partition, charges and both byte denominators."""
    names = ("Flat","QFlat","RR","QQ") + (("Four",) if seed==663 else ())
    exact = set(doc["ids"]["Flat"]["retained"])
    check(doc["seed"]==seed and doc["draws"]==20000 and len(exact)==580 and
          set(doc["placements"])==set(ORDERS), "experiment or denominator")
    retained = {k:[] for k in names}
    result = []
    for order in ORDERS:
        part = doc["placements"][order]
        check(part["old"]["queries"]==OLD and part["cost"]["Flat"]["total"]==SCAN,
              (order,"panel or scan"))
        for arm in names:
            ids = part["ids"][arm]
            info = part["old"][arm]
            hits,gains,miss = (set(ids[k]) for k in ("retained","gained","lost"))
            check(all(type(i) is int and 0<=i<OLD for i in hits|gains|miss) and
                  all(ids[k]==sorted(v) and len(v)==info[m] for k,v,m in
                      (("retained",hits,"kept"),("gained",gains,"gained"),("lost",miss,"lost")))
                  and hits<=exact and miss==exact-hits and gains.isdisjoint(exact)
                  and info["all"]==len(hits|gains) and info["retention"]["point"]==len(hits)/580,
                  (order,arm,"old query IDs"))
            retained[arm].append(hits|gains)
        check(retained["Flat"][-1]==exact and retained["QFlat"][-1]==retained["QFlat"][0],
              (order,"fixed controls"))
        diag = doc["diagnostics"][order]
        storage = part["storage"]
        pack = diag["pack"]
        check(pack["n"]==N and pack["payload_bytes"]==stride*N and
              pack["packed_bytes"]==storage["packed_bytes"]==pack["metadata_bytes"]+stride*N and
              storage["expanded_bytes"]==pack["expanded_bytes"]==pack["metadata_bytes"]+3072*N and
              pack["graph_allocated_bytes"]==diag["QQ"]["allocated_bytes"] and
              storage["ratio"]==storage["packed_bytes"]/storage["raw_bytes"],(order,"storage"))
        methods = []
        for arm,field in (("RR","raw_bytes"),("QQ","packed_bytes")):
            cost = part["cost"][arm]
            item = diag[arm]
            proof = doc["verification"]["placements"][order][arm]
            absent,outside = (set(proof["lost"][k]) for k in ("absent","ranked_out"))
            hits = retained[arm][-1]
            check(absent.isdisjoint(outside) and absent|outside==exact-hits and
                  (arm!="QQ" or all(part["losses"][k]==v for k,v in proof["lost"].items())),
                  (order,arm,"base candidates"))
            check(cost["queries"]==Q and cost["build"]==item["writes"]["reads"] and
                  cost["reads"]==item["queries"]["total"]==proof["bill"]["reads"] and
                  cost["total"]==cost["build"]+cost["reads"] and item["queries"]["max"]<=1010 and
                  item["allocated_bytes"]==proof["allocated_bytes"]==5264+3849*N,
                  (order,arm,"work or native allocation"))
            state = "".join("h" if i in hits else "a" if i in absent else "r" if i in outside
                            else "m" for i in range(OLD))
            methods.append(dict(state=state,disk=storage[field],ram=item["allocated_bytes"],
                                build=cost["build"],reads=cost["reads"]))
        decision = dict(quality=len(exact&retained["QQ"][-1])>=522,
                        cheaper=part["cost"]["QQ"]["total"]<SCAN,
                        smaller=4*storage["packed_bytes"]<=storage["raw_bytes"])
        check(decision==part["decision"] and all(decision.values())==part["passed"],(order,"verdict"))
        result.append(methods)
    for arm,sets in retained.items():
        shared = set.intersection(*sets)
        hist = Counter(sum(i in s for s in sets) for i in exact)
        common = doc["common"]["old"][arm]
        check(doc["ids"][arm]==dict(retained=sorted(shared&exact),gained=sorted(shared-exact),
              lost=sorted(exact-shared)) and common["kept"]==len(shared&exact) and
              common["hist"]==[hist[i] for i in range(5)],(arm,"common hits"))
    criteria = {k:all(p["decision"][k] for p in doc["placements"].values())
                for k in ("quality","cheaper","smaller")}
    check(doc["decision"]==criteria and doc["passed"]==all(criteria.values()),"combined decision")
    scans = ["".join("h" if i in group[0] else "m" for i in range(OLD))
             for group in (retained["Flat"],retained["QFlat"])]
    return result,scans


def data(orders,six):
    content = [(folder/"audit.json").read_bytes() for folder in (orders,six)]
    hashes = [sha256(v).hexdigest() for v in content]
    check(hashes[0]==F661,"unexpected F661 evidence")
    before,after = [json.loads(v) for v in content]
    four,scan4 = verified(before,661,388)
    sixbit,scan6 = verified(after,663,580)
    check(scan4[0]==scan6[0],"raw scan changed")
    blocks = []
    for name,(raw,a),(repeat,b) in zip(ORDERS,four,sixbit,strict=True):
        check(raw==repeat and before["placements"][name]["ids"]["QQ"]==
              after["placements"][name]["ids"]["Four"],(name,"changed comparison"))
        blocks.append([raw,a,b])
    return dict(graph=blocks,scans=[*scan4,scan6[1]],hashes=hashes)


def build(orders,six,page):
    check(page.resolve() not in {(p/"audit.json").resolve() for p in (orders,six)},"output path")
    evidence = json.dumps(data(orders,six),allow_nan=False,separators=(",",":")).replace("<",r"\u003c")
    page.write_text(PAGE.replace("__GRAPH_DATA__",evidence),encoding="utf-8")


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Memory under compression · F661 and F663</title>
<style>
*{box-sizing:border-box}
:root{--ink:#102d35;--dim:#4b6468;--edge:#cedbd7;--paper:#f5f6f1;--raw:#34536c;
--four:#b65422;--six:#007669;--pale:#e6f2ee;--miss:#993a1c;--wash:#f9e8dc}
body{margin:auto;padding:clamp(12px,3vw,38px);max-width:1240px;background:var(--paper);
color:var(--ink);font:15px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
header,.row,.legend,nav,.controls{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,.row{justify-content:space-between}
header,.kicker{font:700 12px/1.35 ui-monospace,monospace;letter-spacing:.09em}
header{border-top:3px solid var(--ink);padding:12px 0 0}
header span:last-child,.kicker{color:var(--dim)}
h1{font:500 clamp(32px,4.3vw,53px)/1.05 Georgia,serif;letter-spacing:-.04em;margin:22px 0 10px}
h2{font-size:19px;letter-spacing:-.025em;line-height:1.24;margin:0}
p{margin:8px 0 12px;max-width:92ch}
small,.note,label,footer{font-size:13px;color:var(--dim)}
#lede{font-size:16px;margin-bottom:22px}
section{border:1px solid var(--edge);background:#fffefa;border-radius:12px;padding:clamp(14px,1.85vw,23px);min-width:0}
.overview{display:grid;grid-template-columns:1.35fr 1fr;gap:14px;align-items:start}
.stack{display:grid;gap:14px;min-width:0}
button,select{font:600 14px/1.35 system-ui,sans-serif;color:var(--ink);cursor:pointer;
background:#fff;border:1px solid #9fb3ae;border-radius:6px;padding:7px 9px;max-width:100%}
button:disabled,select:disabled{opacity:.5;cursor:default}
button:hover:enabled,select:hover:enabled{border-color:var(--six)}
:focus-visible{outline:3px solid #439aa8;outline-offset:2px}
.legend{gap:6px 17px;margin-top:13px;font-size:13px;font-weight:650}
.raw{--tone:var(--raw)}.four{--tone:var(--four)}.six{--tone:var(--six)}
.dot{display:inline-block;width:10px;height:10px;border-radius:2px;background:var(--tone);margin-right:5px}
.group,.axis{display:grid;grid-template-columns:80px minmax(50px,1fr) 111px;align-items:center;
column-gap:10px;padding:9px;width:100%;font-size:13px;text-align:left}
.group{border-color:transparent;background:none;line-height:1.2;border-top-color:#dfe7e4;border-radius:6px}
.group[aria-pressed=true]{background:var(--pale);border-color:#b3d6ca}
.group>b{font-size:14px;grid-row:1/4}
.axis{margin-top:16px;line-height:1;color:var(--dim);font-size:12px}
.ticks,.rail{position:relative}
.ticks{height:12px}
.ticks b{position:absolute;left:var(--cut);transform:translateX(-50%);color:var(--miss);white-space:nowrap}
.ticks span:last-child{float:right}
.rail{height:10px;background:#e0e8e5;border-radius:2px;margin:6px 0}
.bar{display:block;background:var(--tone);height:100%;border-radius:2px}
.rail:after{content:"";position:absolute;left:var(--cut);top:-6px;bottom:-6px;border-left:2px dotted #1a1812;
box-shadow:-1px 0 #fff9}
.count{text-align:right;font-size:13px;font-weight:500}
.count strong{float:left;font-weight:780}
.bad{color:var(--miss)}.good{color:var(--six)}
#orderNote{margin-bottom:0}
#common{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-top:16px}
#common>div{border-top:3px solid var(--tone);padding-top:6px}
#common strong{display:block;font-size:clamp(24px,2.25vw,31px);letter-spacing:-.04em;line-height:1.1}
#common span{font-weight:700;font-size:13px}
table{width:100%;border-collapse:collapse;font-size:13px;text-align:right;margin:12px 0}
th,td{padding:5px 4px;border-bottom:1px solid #dce3df}
th:first-child,td:first-child{text-align:left;padding-left:0}
th:last-child,td:last-child{padding-right:0}
tbody th{font-weight:500}
#costs tr:nth-child(2),#costs tr:last-child{font-weight:700}
#costs tr:nth-child(3) th,#costs tr:nth-child(3) td{padding-bottom:10px}
#costs tr:nth-child(4) th,#costs tr:nth-child(4) td{padding-top:10px}
#inspect{margin-top:14px}
.controls{gap:12px;margin-top:16px;align-items:flex-end}
label{display:grid;gap:3px;font-weight:600}
.controls label:first-child{min-width:150px}
.controls label:nth-child(2){min-width:235px}
nav{gap:6px}
nav button{font-size:18px;line-height:1;height:36px}
#filtered{padding:6px 0;font-size:13px}
#detail{display:grid;grid-template-columns:1.45fr 1fr;gap:24px;align-items:center;margin-top:10px}
#cases{table-layout:fixed;text-align:center;font-size:14px;border-collapse:separate;border-spacing:4px}
#cases th,#cases td{border:none;padding:6px 3px}
#cases td{font-weight:650;border-radius:4px}
td.h{color:#045c53;background:#dcefe8}
td.a{color:#944127;background:var(--wash)}
td.r{color:#603361;background:#f2e6f2}
td.m{color:#4b5a62;background:#edf0f1}
#cases tr.active th{text-decoration:underline;text-underline-offset:5px;font-weight:750}
#cases tr:last-child td{border:1px solid #a5b5b6}
aside{background:#f1f4f0;border-radius:8px;padding:14px 16px;font-size:14px}
aside p:last-child,.stack p:last-child{margin-bottom:0}
footer{margin:15px 0}
summary{cursor:pointer;font-weight:650}
code{font-size:12px;overflow-wrap:anywhere}
[hidden]{display:none!important}
@media(max-width:940px){.overview{grid-template-columns:1fr}.stack{grid-template-columns:1fr 1.4fr}
#detail{grid-template-columns:1fr}#costs{font-size:12px}}
@media(max-width:750px){.stack{grid-template-columns:1fr}#detail{gap:5px}
.group,.axis{grid-template-columns:65px minmax(20px,1fr) 89px;column-gap:6px;padding:8px 3px}
.group>b,.count{font-size:12px}.axis{font-size:11px}
header{font-size:10px}#lede{font-size:15px}
#cases{font-size:12px;border-spacing:2px}#cases th,#cases td{padding:6px 1px}
#costs{font-size:clamp(10.5px,2.95vw,13px)}#costs th,#costs td{padding:6px 2px}
.controls label:nth-child(-n+2){width:100%}#filtered{width:100%;padding:0}
.legend{font-size:12px;gap:8px}#common{gap:9px}
h2{font-size:18px}.dot{margin-right:3px;width:8px;height:8px}
body{font-size:14px}.row{gap:8px}}
</style></head>
<body>
<header><span>MEMORY RESEARCH &nbsp; / &nbsp; GRAPH SEARCH</span><span>F652 &nbsp; F661 &nbsp; F663</span></header>
<h1>How many earlier hits survive compression?</h1>
<p id="lede"></p>
<main>
<div class="overview">
<section>
<div class="row"><h2>Retention by insertion order</h2>
<select id="scale" aria-label="Bar scale"><option value="80">80–100% scale</option>
<option value="0">0–100% scale</option></select></div>
<p class="note">An exhaustive search with raw keys found the target in the first four results for 580 of 638 old questions. Each graph needs to keep at least <b>522 of those 580</b> in each order.</p>
<div class="legend" id="legend"></div>
<div id="chart" aria-label="Select an insertion order for its costs and question changes">
<div class="axis"><span>Order</span><div class="ticks"><span id="left"></span>
<b>90%</b><span id="right">100%</span></div><span style="text-align:right">Kept of 580</span></div>
<div id="bars"></div></div>
<p class="note" id="orderNote"></p>
<p class="note" id="delta"></p>
<p class="note">Each graph indexes 131,072 passages. Construction and lookup use the same decoded keys. All 934 queries stay in float32.</p>
</section>
<div class="stack">
<section>
<h2>Same hits in all four orders</h2>
<div id="common"></div>
<p class="note">A question counts here only if the graph kept it every time. The 90% rule applies separately to each order.</p>
</section>
<section>
<div class="row"><h2>Storage and work</h2><select id="order" aria-label="Insertion order"></select></div>
<table id="costs" aria-label="Graph storage and scores by precision"></table>
<p class="note">Disk and RAM are in bytes. The compact image includes links and cached scores. Packed keys expand to float32 in memory. RAM includes graph storage and scratch space. It excludes text and queries.</p>
<p class="note">Each compressed graph must occupy at most 25% of its matching raw image and use fewer than 122,421,248 similarity scores for one build and 934 lookups.</p>
</section>
</div></div>
<section id="inspect">
<div class="row"><h2>Which questions changed?</h2><span class="kicker" id="summary" aria-live="polite"></span></div>
<div class="controls">
<label>Compare in<select id="scope"></select></label>
<label>Question group<select id="filter"></select></label>
<label>Old query ID<select id="query"></select></label>
<nav aria-label="Question selection"><button id="prev" aria-label="Previous question">←</button>
<button id="next" aria-label="Next question">→</button></nav><span id="filtered" role="status"></span>
</div>
<div id="detail">
<table id="cases" aria-label="Question outcome by insertion order and precision"></table>
<aside><strong id="caseTitle"></strong>
<p id="caseNote"></p>
<p class="note"><b>Absent</b> means the target never reached the scored base candidates.
<b>Rank &gt; 4</b> means the graph scored it outside the first four.
The scan row tests every passage at each precision.</p></aside>
</div>
<p id="none" hidden>No questions in this group. Choose another comparison.</p>
</section>
</main>
<footer>
<details><summary>Evidence and scope</summary>
<p>One fixed archive and four fixed orders. A hit requires the annotated passage among the first four retrieved. Query IDs start at zero in the F624 panel. The first 638 rows are the old group. These measurements concern retrieval. They do not establish answer accuracy, latency or performance on new streams.</p>
<p>F652 supplied the raw graph. F661 and F663 audited its four-bit and six-bit comparisons. The viewer checks hit identities, work totals, compact sizes and decisions against the two audit files.</p>
<div id="hashes"></div>
</details>
</footer>
<script>
"use strict"
const {graph,scans,hashes} = __GRAPH_DATA__
const $ = id => document.getElementById(id)
const labels = ['Raw','4-bit','6-bit'], colors = ['raw','four','six']
const names = ['Original','Last','Shuffle','Half']
const notes = ['The old records are in the first 1,024 passages.','The first 1,024 passages moved to the end.',
'All passages were shuffled with seed 632.','The shuffled order rotated by 65,536 positions.']
const all = Array.from(scans[0],(_,i)=>i)
const exact = all.filter(i=>scans[0][i]==='h')
const hit = (s,i)=>s[i]==='h'
const kept = graph.map(row=>row.map(m=>exact.filter(i=>hit(m.state,i)).length))
const common = labels.map((_,k)=>exact.filter(i=>graph.every(row=>hit(row[k].state,i))).length)
const percent = v => (100*v).toFixed(2)+'%'
const num = v => v.toLocaleString('en-US')
const dot = k => '<i aria-hidden="true" class="dot '+colors[k]+'"></i>'+labels[k]
const options = list => list.map((s,i)=>'<option value="'+i+'">'+s+'</option>').join('')
const heading = first=>'<thead><tr><th>'+first+'</th>'+labels.map((s,k)=>'<th scope="col">'+dot(k)+'</th>').join('')+'</tr></thead>'
const check = k=>{
  const weak = names.filter((_,o)=>kept[o][k]<522)
  if(weak.length) return labels[k]+' fell below 90% in '+weak.join(' and ')+'.'
  const ok = graph.every(row=>row[k].disk*4<=row[0].disk && row[k].build+row[k].reads<122421248)
  return labels[k]+(ok?' met the retention, storage and work limits in every order.':' met the retention floor but missed a cost limit.')
}
$('lede').textContent = check(1)+' '+check(2)
$('legend').innerHTML=labels.map((s,k)=>'<span>'+dot(k)+(k===0?' · float32':'')+'</span>').join('')
$('common').innerHTML=common.map((n,k)=>'<div class="'+colors[k]+'"><span>'+labels[k]+'</span><strong>'+n+'</strong><small>'+percent(n/580)+'</small></div>').join('')
$('hashes').innerHTML=hashes.map((s,k)=>'<p>F'+(k?663:661)+' audit SHA-256<br><code>'+s+'</code></p>').join('')
$('order').innerHTML=options(names)
$('scope').innerHTML=options([...names,'All four together'])
$('filter').innerHTML=options(['Raw hit lost at 4 bits','Raw hit lost at 6 bits','6-bit gain over 4-bit',
 '6-bit loss against 4-bit','4-bit gain over raw','6-bit gain over raw','Raw scan hits sensitive to order',
 'All 580 raw scan hits','Other 58 old questions','All 638 old questions'])
let order=1, scope=1
const at=(i,k)=>scope===4?graph.every(row=>hit(row[k].state,i)):hit(graph[scope][k].state,i)
function chart(){
 const low=Number($('scale').value)
 $('left').textContent=low?'80%':'0–100%'
 $('right').hidden=!low
 $('chart').style.setProperty('--cut',percent((90-low)/(100-low)))
 $('bars').innerHTML=kept.map((row,o)=>{
   const desc=row.map((n,k)=>labels[k]+' '+n+' of 580').join(', ')
   return '<button type="button" class="group" data-order="'+o+'" aria-pressed="'+(o===order)+'" aria-label="'+names[o]+', '+desc+'"><b>'+names[o]+'</b>'+
     row.map((n,k)=>{
       const width=100*(100*n/580-low)/(100-low)
       return '<span class="rail '+colors[k]+'"><span class="bar" style="width:'+Math.max(0,width)+'%"></span></span>'+
         '<span class="count '+(n<522?'bad':'')+'"><strong>'+n+'</strong>'+percent(n/580)+'</span>'
     }).join('')+'</button>'
 }).join('')
}
function costs(){
 const rows=graph[order]
 const metrics=[
  ['Disk image',m=>num(m.disk)],['Share of raw',m=>percent(m.disk/rows[0].disk)],
  ['Graph RAM',m=>num(m.ram)],['Build scores',m=>num(m.build)],
  ['Query scores',m=>num(m.reads)],['Total scores',m=>num(m.reads+m.build)]]
 $('costs').innerHTML=heading('Measure')+'<tbody>'+metrics.map(([name,f])=>'<tr><th scope="row">'+name+'</th>'+rows.map(m=>'<td>'+f(m)+'</td>').join('')+'</tr>').join('')+'</tbody>'
 const changes=[1,2].map(k=>{
  const gained=exact.filter(i=>hit(rows[k].state,i)&&!hit(rows[0].state,i))
  const lost=exact.filter(i=>!hit(rows[k].state,i)&&hit(rows[0].state,i))
  return labels[k]+' gained '+gained.length+' and lost '+lost.length
 })
 $('delta').textContent='Compared with raw, '+changes.join(', while ')+'.'
 $('orderNote').innerHTML='<b>'+names[order]+'</b> · '+notes[order]+' Select a bar group to update costs and questions.'
}
function show(){
 const empty=!$('query').options.length
 $('query').disabled=$('next').disabled=$('prev').disabled=empty
 $('detail').hidden=empty
 $('none').hidden=!empty
 const count=$('query').options.length
 $('filtered').textContent=empty?'0 questions':($('query').selectedIndex+1)+' of '+count+' questions'
 if(empty)return
 const i=Number($('query').value)
 const words={h:'Hit',a:'Absent',r:'Rank > 4',m:'Miss'}
 const rows=[...graph.map(g=>g.map(m=>m.state)),scans]
 $('cases').innerHTML=heading('Search')+'<tbody>'+rows.map((r,o)=>
  '<tr class="'+(o===scope && scope<4?'active':'')+'"><th scope="row">'+(names[o]||'Full scan')+'</th>'+
  r.map(s=>'<td class="'+s[i]+'">'+words[s[i]]+'</td>').join('')+'</tr>').join('')+'</tbody>'
 const tally=labels.map((s,k)=>s+' '+graph.filter(g=>hit(g[k].state,i)).length+'/4')
 $('caseTitle').textContent='Query '+i+' · '+(hit(scans[0],i)?'Raw scan hit':'Outside the 580')
 $('caseNote').textContent=tally.join('  ·  ')+'. '+(hit(scans[0],i)?
   'Each fraction counts orders where the correct passage made the first four.':
   'This question contributes to total successes only. Misses here have no candidate diagnosis.')
}
function filter(){
 const value=Number($('filter').value)
 const pairs=[[0,1],[0,2],[2,1],[1,2],[1,0],[2,0]]
 const selected=value<6?exact.filter(i=>at(i,pairs[value][0])&&!at(i,pairs[value][1])):
   value===6?exact.filter(i=>labels.some((_,k)=>new Set(graph.map(g=>hit(g[k].state,i))).size>1)):
   value===7?exact:value===8?all.filter(i=>!hit(scans[0],i)):all
 $('summary').textContent=selected.length+(selected.length===1?' QUESTION':' QUESTIONS')
 $('query').innerHTML=selected.map(i=>'<option value="'+i+'">'+i+'</option>').join('')
 show()
}
function choose(o){
 scope=o
 $('scope').value=String(scope)
 if(o!==4){
  order=o
  $('order').value=String(order)
  document.querySelectorAll('.group').forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.order===order)))
  costs()
 }
 filter()
}
$('scale').onchange=chart
$('order').onchange=e=>choose(+e.target.value)
$('scope').onchange=e=>choose(+e.target.value)
$('bars').onclick=e=>{
 const b=e.target.closest('button')
 if(b)choose(+b.dataset.order)
}
$('filter').onchange=filter
$('query').onchange=show
function step(d){
 const s=$('query')
 s.selectedIndex=(s.selectedIndex+s.options.length+d)%s.options.length
 show()
}
$('prev').onclick=()=>step(-1)
$('next').onclick=()=>step(1)
chart()
choose(1)
</script></body></html>
"""


if __name__=="__main__":
    if len(sys.argv)!=4:
        sys.exit("usage: python -m e5_memory.graph_page ORDERS SIX PAGE")
    build(*map(Path,sys.argv[1:]))
