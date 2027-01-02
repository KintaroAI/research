"""F639. Produce a portable, offline comparison from the audited summary."""
from hashlib import sha256
import json
from pathlib import Path
import sys


def payload(folder):
    audit = json.loads((folder / "audit.json").read_text(encoding="utf-8"))

    def checked(name):
        raw = (folder / name).read_bytes()
        if sha256(raw).hexdigest() != audit["files"][name]:
            raise ValueError(f"{name} changed since the audit")
        return json.loads(raw)

    summary, replay = checked("summary.json"), checked("replay.json")
    decision, work = audit["decision"], summary["work"]
    if (not decision["operations_verified"] or summary["passed"] != decision["passed"]
            or summary["work"] != audit["work"] or work["query"]["count"] != replay["queries"]):
        raise ValueError("Mismatch in operation counts or decision")
    scales = summary["scales"]
    for snap in replay["snapshots"]:
        scale = scales[str(snap["n"])]
        scale["requests"] = snap["queries"]
        scale["clipped"] = snap["native"]["clipped"]
        scale["bytes"] = snap["bounded"]["bytes"]
        costs = scale["cost"]
        for name, build in costs["build"].items():
            if costs[name]["cumulative_queries"] + build != costs[name]["cumulative_total"]:
                raise ValueError(f"Unbalanced work total for {name}")
    return dict(scales=scales, decision=decision, work=work, replay_seconds=replay["seconds"])


HTML = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>F639 · What does a hard limit on graph work cost?</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f6f6f1;color:#17313e;font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1040px,94%);margin:auto;padding:2rem 0}
header{border-left:5px solid #0a705c;padding-left:1.08rem}
header small{color:#076251;text-transform:uppercase;letter-spacing:.12em;font-size:.78rem;font-weight:740}
h1,h2,h3{letter-spacing:-.033em;line-height:1.16;margin:.32em 0}
h1{font-size:clamp(1.84rem,4.5vw,2.65rem)}
h2{margin-top:1.24em;font-size:clamp(1.36rem,3.2vw,1.72rem)}
h3{font-size:1rem;letter-spacing:0}
p{max-width:96ch;margin:.6rem 0}
#answer{font-size:1.11rem;font-weight:650}
.note,small,footer{font-size:.92rem;color:#4c616a}
.cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.8rem;margin:1rem 0}
article,.box{background:white;border:1px solid #dae2df;border-radius:.76rem}
article{padding:.86rem 1rem}
article:first-child{color:white;background:#124d50}
article strong{font-size:clamp(1.4rem,3.4vw,1.88rem);line-height:1.18}
article small{display:block;margin-top:.35rem}
article:first-child small{color:#d1eee3}
.controls,nav,.legend{display:flex;align-items:end;flex-wrap:wrap;gap:.6rem .9rem}
.controls{margin:1rem 0}
button,select{font:inherit;color:inherit;cursor:pointer;border:1px solid #a4b9ba;border-radius:.48rem;
 background:white;min-height:2.62rem;padding:.45rem .65rem;max-width:100%}
label{display:grid;gap:.24rem;max-width:100%;font-size:.92rem;font-weight:650}
button:disabled{opacity:.43;cursor:default}
button:hover:enabled,select:hover{border-color:#106c5a}
:focus-visible{outline:3px solid #a5431e;outline-offset:3px}
nav{gap:.34rem}
.check{display:flex;align-items:center;gap:.43rem;min-height:2.62rem}
.check input{width:1.12rem;height:1.12rem;accent-color:#075a4c;margin:0}
.legend{font-size:.86rem;color:#445c66;gap:.36rem 1rem}
.legend i{display:inline-block;margin-right:.35rem;width:.87rem;height:.68rem;border-radius:.2rem}
.quality{background:#087562}.writes{background:#ad591e}.reads{background:#3a638e}
.box{overflow:auto;margin:.68rem 0}
.grid{display:grid;grid-template-columns:5rem repeat(2,minmax(0,1fr));align-items:center;gap:1.6rem;
 padding:.46rem 1rem;border-bottom:1px solid #dde5e2;font-size:.91rem}
.grid:first-child{background:#e3ece9;font-weight:690}
.grid:last-child{border:0}
.metric{display:flex;align-items:center;justify-content:space-between;gap:.13rem;flex-wrap:wrap}
.metric span{color:#4e636b}
.track{height:.72rem;background:#e8ebed;border-radius:.4rem;display:flex;overflow:hidden;margin-top:.26rem}
.bound,.bound>*{background-color:#e3f2eb}
.bound .track{background:#cfdfdc}
#comparison{max-width:none;background:#e2ece8;border-radius:.58rem;padding:.7rem .88rem}
details{margin:.84rem 0}
summary{cursor:pointer;font-size:.97rem;font-weight:660;color:#05624f}
table{border-collapse:collapse;white-space:nowrap;width:100%;font-size:.91rem;text-align:right}
th,td{padding:.53rem .65rem;border-bottom:1px solid #e2e8e5}
th:first-child{position:sticky;left:0;text-align:left;background:white}
thead th,thead th:first-child{background:#e3ece9}
tr:last-child>*{border-bottom:0}
tr.bound th:first-child{background:#e3f2eb}
footer{border-top:1px solid #ccd9d6;margin-top:1.4rem;padding-top:1rem}
@media(max-width:740px){
 main{padding-top:1.25rem}
 header{padding-left:.74rem}
 .cards{grid-template-columns:1fr;gap:.46rem}
 article{padding:.62rem .8rem;display:grid;grid-template-columns:1fr auto;align-items:center}
 article small{grid-column:1/-1;margin-top:.08rem}
 .grid{gap:.74rem;grid-template-columns:3.5rem repeat(2,minmax(0,1fr));padding:.4rem .6rem;font-size:.84rem}
 th,td{font-size:.85rem;padding:.43rem .56rem}
}
@media(max-width:465px){
 .grid{padding:.41rem .39rem;gap:.5rem;grid-template-columns:3rem repeat(2,minmax(0,1fr));font-size:.8rem}
 .metric{display:grid;gap:0}
 .controls{gap:.55rem}
 article strong{font-size:1.18rem}
 .check{min-height:2rem}
}
</style>
<main>
<header>
<small>F639 · Top-four retrieval</small>
<h1>What do limits on writes and searches cost?</h1>
<p id="answer"></p>
<p class="note">Flat scores every stored window. Bound builds and searches a graph with a limit on each operation.
The test required 522 of the same 580 old hits, no budget overruns and fewer total comparisons than Flat.</p>
</header>
<div id="cards" class="cards"></div>
<p id="trade"></p>
<p class="note">Comparison counts measure similarity work. They do not predict elapsed time.
All measurements use one arrival order and supplied questions. No answer model is evaluated.</p>

<h2>Explore the growing archive</h2>
<div class="controls">
<nav aria-label="Archive size">
<button id="prev" aria-label="Previous size">←</button>
<label>Visible windows<select id="size"></select></label>
<button id="next" aria-label="Next size">→</button>
</nav>
<label>Questions<select id="group"></select></label>
<label>Evidence measure<select id="metric">
<option value="kept">Flat hits kept</option><option value="all">All sources found</option><option value="any">Any source found</option>
</select></label>
<label class="check"><input id="include" type="checkbox" checked>Include writes</label>
</div>
<p id="comparison" aria-live="polite"></p>
<div class="legend"><span><i class="quality"></i>Evidence at this size</span>
<span id="writeLegend"><i class="writes"></i>Writes so far</span><span><i class="reads"></i>Searches so far</span></div>
<div class="box" id="bars"></div>
<p class="note" id="billing"></p>
<p class="note"><b>H32</b> is the original HNSW graph. <b>Cut</b> stops its recorded search at the budget.
<b>Same</b> runs the new bounded search on the original graph. <b>Bound</b> changes the graph construction too.
<b>Time</b> and <b>Near</b> are trees paired by arrival and similarity.</p>
<details open><summary>Separate lost hits, new wins and partial evidence</summary>
<div class="box" id="evidence"></div>
<p class="note">A complete hit finds every required source in the top four. Kept and lost divide the Flat hits.
Kept plus gained gives all complete hits. Overlap counts addresses shared with Flat across all four positions,
regardless of order. Native is a separate precision check on the final full scan.</p></details>

<h2>What did each write and search cost?</h2>
<p id="limits"></p>
<div class="box" id="operations"></div>
<p class="note" id="times"></p>
<details><summary>Inspect cumulative work at each doubling</summary>
<div class="box" id="history"></div>
<p class="note">Retention here follows the same 638 old questions at every size. Flat can lose a hit when new competitors
enter the top four. Each comparison total includes every insertion and every search so far.</p></details>
<details><summary>Check the operation limits and memory footprint</summary>
<p id="caps"></p><p id="memory"></p><p id="other" class="note"></p>
<p class="note">The read budget starts at 352 comparisons and rises by 94 per doubling after 1,024 windows.
A write also allows up to 64 neighbor comparisons at each joined level. The maximum allowed level is
the floor of one quarter of the base-two logarithm of the resulting size. The audit checked every operation at its own size.</p>
</details>
<footer>Frozen E5 · 768 coordinates · One CPU thread · The comparison excludes encoding, initial allocation, snapshots and audit work.</footer>
</main>
<script>
const {scales,decision,work,replay_seconds}=DATA
const $=id=>document.getElementById(id)
const fmt=(x,d=0)=>x.toLocaleString('en-US',{maximumFractionDigits:d})
const pct=(x,y)=>y?(100*x/y).toFixed(1)+'%':'—'
const ratio=(x,y)=>fmt(x)+' / '+fmt(y)
const millions=n=>(n/1e6).toFixed(2)+' M'
const join=(a,f)=>a.map(f).join('')
const sizes=Object.keys(scales).map(Number).sort((a,b)=>a-b)
const last=sizes.at(-1),end=scales[last]
const methods=['Flat','H32','Cut','Same','Bound','Time','Near']
const groups={old:'Old · 638',newer:'Newer · 168',two:'Two sources · 64',three:'Three sources · 32',four:'Four sources · 32'}
const b=end.old.Bound,d=decision,w=work
$('answer').textContent='At '+fmt(last)+' windows, Bound kept '+d.retained+' of the '+d.eligible+
 ' old hits found by a full scan. Including writes, it used '+pct(d.total,d.flat_total)+' of Flat’s comparisons and '+
 (d.passed?'met':'missed')+' the joint target.'
$('cards').innerHTML=join([
 ['Old hits kept',pct(d.retained,d.eligible),b.lost+' lost · '+b.gained+' gained · '+ratio(b.all,end.old.queries)+' total hits'],
 ['Graph writes',millions(w.insert.reads),fmt(last)+' insertions · '+pct(w.insert.reads,d.total)+' of Bound work'],
 ['Graph searches',millions(w.query.reads),fmt(w.query.count)+' requests · '+fmt(w.query.max)+' peak comparisons']
],([label,x,s])=>'<article><h3>'+label+'</h3><strong>'+x+'</strong><small>'+s+'</small></article>')
$('trade').textContent='The original graph kept '+end.old.H32.kept+' old hits. The new search on that graph kept '+end.old.Same.kept+
 '. Limiting writes too reduced construction from '+millions(end.cost.build.Same)+' to '+millions(end.cost.build.Bound)+
 ' comparisons. Bound kept '+(end.old.Same.kept-b.kept)+' fewer hits. The paired 95% interval for the retention change was '+
 b.vs_same.ci95.map(x=>(100*x).toFixed(2)).join(' to ')+' percentage points across '+b.vs_same.articles+' articles.'
function table(id,title,head,rows){
 $(id).innerHTML='<table aria-label="'+title+'"><thead><tr>'+join(head,k=>'<th scope="col">'+k+'</th>')+
 '</tr></thead><tbody>'+join(rows,([key,...v])=>'<tr class="'+(key==='Bound'||key===fmt(size)?'bound':'')+
 '"><th scope="row">'+key+'</th>'+join(v,x=>'<td>'+x+'</td>')+'</tr>')+'</tbody></table>'
}
let size=last
for(const n of sizes)$('size').add(new Option(fmt(n),n))
for(const [k,name] of Object.entries(groups))$('group').add(new Option(name,k))
function render(){
 const s=scales[size],c=s.cost
 $('size').value=size
 $('prev').disabled=size===sizes[0]
 $('next').disabled=size===last
 $('group').querySelector('[value=newer]').disabled=size!==last
 if(size!==last&&$('group').value==='newer')$('group').value='old'
 const g=s[$('group').value],v=g.Bound,base=g.Flat.all
 const metric=$('metric').value,paid=$('include').checked
 const count=metric==='kept'?base:g.queries
 const price=m=>paid?c[m].cumulative_total:c[m].cumulative_queries
 const max=Math.max(...methods.map(price))
 const requests=sizes.filter(n=>n<=size).reduce((a,n)=>a+scales[n].requests,0)
 const single=['old','newer'].includes($('group').value)
 $('comparison').textContent=(base?'Bound kept '+v.kept+' of '+base+' complete Flat hits. It lost '+v.lost+' and gained '+v.gained+'. ':
    'Flat had no complete hits, so retention is undefined. ')+
    (single?'That gives '+v.all+' hits on '+g.queries+' questions.':
     'Bound found all sources on '+v.all+' of '+g.queries+' questions and at least one source on '+v.any+'.')+
    (v.retention?' The 95% interval for the share kept is '+v.retention.ci95.map(x=>pct(x,1)).join(' to ')+'.':'')
 $('writeLegend').hidden=!paid
 const bar=(key,x,den)=>'<i class="'+key+'" style="width:'+(den?100*x/den:0)+'%"></i>'
 const cell=(main,note,bars)=>'<div><div class="metric"><strong>'+main+'</strong><span>'+note+
  '</span></div><div class="track">'+bars+'</div></div>'
 $('bars').innerHTML='<div class="grid"><span>Method</span><span>'+$('metric').selectedOptions[0].text+
  '</span><span>'+(paid?'Total':'Search')+' comparisons · % of Flat</span></div>'+join(methods,m=>{
    const k=g[m][metric],p=price(m)
    return '<div class="grid '+(m==='Bound'?'bound':'')+'"><b>'+m+'</b>'+
     cell(count?ratio(k,count):'No base',pct(k,count),bar('quality',k,count))+
     cell(fmt(p),pct(p,price('Flat')),(paid?bar('writes',c.build[m],max):'')+bar('reads',c[m].cumulative_queries,max))+'</div>'
 })
 $('billing').textContent='Work covers all '+fmt(requests)+' searches through this size, across all groups. '+
  (paid?'Bound spent '+fmt(c.build.Bound)+' comparisons on writes and '+fmt(c.Bound.cumulative_queries)+' on searches.':
   'Search-only view excludes '+fmt(c.build.Bound)+' Bound write comparisons. The decision includes them.')+
  ' The longest cost bar sets the scale. Newer questions appear only at the final size.'
 table('evidence','Evidence at four',['Method','Kept','Lost','Gained','All / '+g.queries,'Any / '+g.queries,'Overlap / '+fmt(g.queries*4)],
  [...methods,...(g.Native?['Native']:[])].map(m=>{const a=g[m];return [m,a.kept,a.lost,a.gained,a.all,a.any,fmt(a.overlap)]}))
 const level=Math.floor(Math.log2(size)),cap=352+94*(level-10),write=cap+64*(Math.floor(level/4)+1)
 $('limits').textContent='At '+fmt(size)+' windows, each Bound search allows '+fmt(cap)+' comparisons. The insertion reaching this size allows '+
  fmt(write)+'. H32 ran past this search budget on '+s.clipped+' of '+s.requests+' requests.'
 table('operations','Comparisons and latency',['Operation','Mean calls','P95 calls','Max calls','Median µs','P95 µs','Max µs'],
  ['writes',...methods].map(m=>{
    const a=c[m]
    return [m==='writes'?'Bound writes':m,...[a.mean,a.p95,a.max].map(x=>fmt(x,1)),
      ...['p50','p95','max'].map(k=>m==='Cut'?'—':fmt(a.ns[k]/1000,1))]
  }))
 $('times').textContent='Writes include all '+fmt(size)+' arrivals so far. Search rows cover the '+s.requests+
  ' requests at this size. H32 timing includes tracing. Cut simulates stopping that trace and has no standalone timing. '+
  'Flat and both tree times come from F624. These implementations and runs differ, so the table cannot establish a speedup.'
 table('history','Old hits and cumulative work',['Windows','Flat hits','H32 kept','Bound kept','Bound %','Bound writes','Bound total','Flat total'],
  sizes.map(n=>{const t=scales[n],a=t.old;return [fmt(n),a.Flat.all,a.H32.kept,a.Bound.kept,
    pct(a.Bound.kept,a.Flat.all),fmt(t.cost.build.Bound),fmt(t.cost.Bound.cumulative_total),fmt(t.cost.Flat.cumulative_total)]}))
 $('caps').textContent='Across all sizes the audit verified '+fmt(w.query.count)+' searches and '+fmt(w.insert.count)+
  ' writes. The sum of the individual limits was '+fmt(w.bound)+' comparisons. Actual work was '+fmt(w.reads)+
  ' against '+fmt(d.flat_total)+' for Flat. Recorded Bound writes took '+w.insert.seconds.toFixed(2)+' seconds and searches took '+
  w.query.seconds.toFixed(2)+' seconds.'
 $('memory').textContent='The saved Bound graph at '+fmt(size)+' windows took '+fmt(s.bytes)+' bytes. The implementation reserved '+
  fmt(w.storage.allocated_at_n)+' bytes for final capacity. All eight saved graphs together took '+
  fmt(sizes.reduce((v,n)=>v+scales[n].bytes,0))+' bytes. The separate replay took '+replay_seconds.toFixed(2)+' seconds.'
 $('other').textContent='Across the full run, Bound also read '+fmt(w.insert.totals.edge_reads+w.query.totals.edge_reads)+
  ' graph edges and made '+fmt(w.insert.totals.queue_checks+w.query.totals.queue_checks)+
  ' queue checks. These operations take time but do not count as similarity calls.'
}
$('size').onchange=()=>{size=Number($('size').value);render()}
for(const id of ['group','metric','include'])$(id).onchange=render
for(const id of ['prev','next'])$(id).onclick=()=>{size=sizes[sizes.indexOf(size)+(id==='prev'?-1:1)];render()}
render()
</script></html>"""


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python page.py OUT")
    folder = Path(sys.argv[1])
    data = json.dumps(payload(folder), separators=(",", ":"), allow_nan=False)
    (folder / "index.html").write_text(HTML.replace("DATA", data.replace("<", r"\u003c")), encoding="utf-8")
