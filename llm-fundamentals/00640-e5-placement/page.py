"""F640. Standalone reader for audited endpoint results."""
from hashlib import sha256
import json
from pathlib import Path
import sys


ORDERS = ("original", "last", "shuffle", "half")
GRAPHS = ("H32", "Cut", "Same", "Bound")
METHODS = ("Flat", *GRAPHS, "WideTime", "WideNear", "Dual")
GROUPS = ("old", "first", "newer", "two", "three", "four")


def load(folder):
    raw = (folder / "summary.json").read_bytes()
    audit = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
    if sha256(raw).hexdigest() != audit["files"]["summary.json"]:
        raise ValueError("Summary changed since the F640 audit")
    summary = json.loads(raw)
    places = audit["placements"]
    common = audit["common"]
    passed = True
    for key in ORDERS:
        p = places[key]
        for method in ("Flat", *GRAPHS):
            cost = p["cost"][method]
            if cost["total"] != cost["build"] + cost["queries"]:
                raise ValueError((key, method, "endpoint work"))
        if p["cost"]["Flat"]["total"] != 122421248 or p["old"]["Flat"]["all"] != 580:
            raise ValueError("Unexpected F640 denominator")
        passed &= p["old"]["Bound"]["kept"] >= 522 and p["cost"]["Bound"]["total"] < 122421248
        for method in METHODS:
            p["old"][method]["ci"] = summary["placements"][key]["old"][method]["retention"]["ci95"]
        places[key] = {k: p[k] for k in (*GROUPS, "cost")}
    for group in GROUPS:
        total = places["original"][group]["Flat"]["all"]
        for method in METHODS:
            s = common[group][method]
            hist = s["hist"]
            counts = [places[k][group][method]["kept"] for k in ORDERS]
            if (len(hist) != 5 or sum(hist) != total or hist[4] != s["kept"]
                    or sum(hist[1:]) != s["union"] or min(counts) < hist[4]
                    or sum(counts) != sum(i*x for i, x in enumerate(hist))):
                raise ValueError((group, method, "inconsistent cross-order counts"))
    if passed != audit["passed"] or passed != summary["passed"]:
        raise ValueError("Per-order decision differs from audit")
    return dict(places=places, common=common, passed=passed, orders=ORDERS, methods=METHODS)


HTML = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>F640 · Does insertion order change which passages survive?</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f6f6f1;color:#17303c;font:16px/1.46 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(970px,94%);margin:auto;padding:2rem 0}
header{border-left:5px solid #106650;padding-left:1.1rem}
header small{color:#076252;text-transform:uppercase;letter-spacing:.1em;font-weight:750;font-size:.8rem}
h1,h2,h3{letter-spacing:-.033em;line-height:1.15;margin:.35em 0}
h1{font-size:clamp(1.9rem,4.5vw,2.66rem)}
h2{margin-top:1.25em;font-size:clamp(1.37rem,3.7vw,1.7rem)}
h3{font-size:1.05rem;letter-spacing:-.012em}
p{max-width:97ch;margin:.52rem 0}
#headline{font-weight:650;font-size:1.11rem}
small,.note,footer{font-size:.92rem;color:#495f69}
button,select{cursor:pointer;font:inherit;padding:.45rem .62rem;max-width:100%;background:white;color:inherit;
 border:1px solid #a4b9ba;border-radius:.45rem;min-height:2.44rem}
button:hover,select:hover{border-color:#186956}
:focus-visible{outline:3px solid #ac4b1e;outline-offset:3px}
label,.legend{font-size:.9rem;font-weight:660;display:flex;align-items:center;gap:.44rem .7rem;flex-wrap:wrap;margin:.8rem 0}
.legend{font-weight:500;color:#47616a}
.legend i{display:inline-block;width:.88rem;height:.68rem;border-radius:.16rem;margin-right:.28rem}
.box,article{background:white;border:1px solid #d7e0de;border-radius:.75rem}
.box{overflow:auto;margin:.7rem 0}
#matrix{padding:.55rem}
.line{display:grid;grid-template-columns:7rem repeat(5,minmax(0,1fr));align-items:center;gap:1rem;
 text-align:center;font-size:.92rem;font-weight:640;padding:.27rem .34rem}
.line:first-child{color:#475f6a}
.line:not(:first-child){cursor:pointer}
.line:nth-child(7){border-top:1px dashed #bbcccb;padding-top:.61rem;margin-top:.38rem}
.line:last-child{margin-bottom:.1rem}
.line div:last-child{font-weight:760;color:#075449}
.line:hover,.selected{background:#eaf4f0;border-radius:.46rem}
.selected button{color:white;background:#12564d;border-color:#12564d}
.track{display:flex;border-radius:.4rem;background:#e6ebed;height:.64rem;overflow:hidden;margin-top:.21rem}
.always{background:#067666}.some{background:#87b9d8}.writes{background:#af5d1e}.search{background:#345e89}
#pattern{padding:.82rem 1rem}
#hist{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:.75rem;text-align:center}
#hist b{font-size:1.21rem}
#hist span{font-size:.86rem;display:block}
#hist div:last-child b{color:#076252}
table{width:100%;border-collapse:collapse;text-align:right;font-size:.91rem;white-space:nowrap}
td,th{padding:.52rem .67rem;border-bottom:1px solid #dde6e2}
th:first-child{position:sticky;left:0;text-align:left;background:white}
thead th,thead th:first-child{background:#e2ebe9}
tr:last-child>*{border-bottom:0}
details{margin:.7rem 0}
summary{cursor:pointer;color:#096553;font-weight:660}
#billing{display:flex;align-items:center;gap:.25rem 1.4rem;flex-wrap:wrap}
input{accent-color:#106354;width:1.12rem;height:1.12rem;margin:0}
#budget{padding:.58rem .9rem}
.bill{display:grid;grid-template-columns:5rem 1fr 8.5rem 4.6rem;align-items:center;gap:.82rem;
 text-align:right;font-size:.93rem;margin:.55rem 0}
.bill b{text-align:left}
.bill .track{height:.95rem;margin:0}
footer{border-top:1px solid #ccd8d6;padding-top:.9rem;margin-top:1.4rem}
@media(max-width:740px){
 main{padding-top:1.3rem}
 header{padding-left:.78rem}
 .line{font-size:.83rem;grid-template-columns:5rem repeat(5,minmax(0,1fr));gap:.55rem;padding:.24rem}
 #matrix{padding:.3rem}
 .line button{padding:.4rem .12rem;font-size:.8rem}
 #pattern,#budget{padding:.68rem}
 td,th{font-size:.85rem;padding:.48rem}
 .bill{grid-template-columns:1fr 1fr 3.72rem;gap:.2rem .48rem;font-size:.87rem;margin:.61rem 0}
 .bill .track{grid-row:2;grid-column:1/-1;height:.68rem}
}
@media(max-width:495px){
 .line{grid-template-columns:3.65rem repeat(5,minmax(0,1fr));gap:.2rem;font-size:.78rem;padding:.17rem .05rem}
 .line:first-child{font-size:.64rem;letter-spacing:-.035em}
 .line button{font-size:.72rem;line-height:1.1}
 #hist{gap:.25rem}
 #hist span{font-size:.76rem}
 #billing label{margin:.27rem 0}
 .legend{font-size:.82rem}
}
</style>
<main>
<header>
<small>F640 · 131,072 passages · Four insertion orders</small>
<h1>Which hits survive every order?</h1>
<p id="headline"></p>
<p class="note" id="decision"></p>
</header>

<h2>The same questions, four builds</h2>
<p>In <b>Original</b>, the old targets lie in the first 1,024 passages. <b>Last</b> moves that block to the end.
<b>Shuffle</b> scatters every passage. <b>Half</b> swaps the halves of that shuffle.
The full scan, Flat, finds the same evidence every time.</p>
<label>Questions<select id="group"></select></label>
<p id="base"></p>
<div class="legend"><span><i class="always"></i>Same hits in all four</span>
<span><i class="some"></i>Additional hits in this order</span></div>
<div class="box" id="matrix" role="group" aria-label="Choose a method to inspect retention"></div>
<p class="note">Select a method. Each bar covers the same set of Flat hits. The final column counts only
questions that stayed correct in every order. The four orders share the same targets and are related observations.</p>
<details><summary>How the methods differ</summary>
<p><b>H32</b> uses a standard HNSW graph. <b>Cut</b> stops a trace of that search at the budget.
<b>Same</b> runs a bounded traversal on the standard graph. <b>Bound</b> limits both graph construction and search.</p>
<p>Wide Time and Wide Near search trees paired by arrival and similarity. Dual combines two narrower paths.
The trees spend 2,020 comparisons per query. Bound allows 1,010 at this size.</p></details>
<article id="pattern" aria-live="polite">
<h3 id="title"></h3>
<p id="change"></p>
<div id="hist"></div>
</article>
<div class="box" id="evidence"></div>
<p class="note">All requires every supporting passage in the top four. Any requires at least one.
Kept and lost divide the Flat hits. Kept plus gained gives all complete hits. Each run answers independently.</p>
<p class="note" id="interval"></p>

<h2>Count writes before comparing searches</h2>
<p>Each order pays for 131,072 writes and 934 searches at the final size.
Earlier searches from F639 are excluded. The cost always covers all question groups.</p>
<div id="billing">
<label>Index<select id="graph"><option>Bound</option><option>H32</option><option>Cut</option><option>Same</option></select></label>
<label><input id="include" type="checkbox" checked>Include writes</label>
</div>
<div class="legend"><span id="buildLegend"><i class="writes"></i>Writes</span>
<span><i class="search"></i>Searches</span><span>Similarity comparisons · share of Flat</span></div>
<div id="budget" class="box"></div>
<p id="billNote" class="note"></p>
<details><summary>Inspect exact costs and limits</summary>
<div class="box" id="cost"></div>
<p class="note">Bound allows at most 1,330 comparisons for a single write and 1,010 for a final lookup.
The primary test counts every comparison, including graph maintenance. A lower comparison count
does not establish a speedup. The tree methods use different budgets and have no build totals in this comparison.</p>
</details>
<footer>Frozen E5 · Retrieval only · One archive · The same graph seed for all orders</footer>
</main>
<script>
const {places,common,passed,orders,methods}=DATA
const $=id=>document.getElementById(id)
const fmt=x=>x.toLocaleString('en-US')
const pct=(x,n)=>n?(100*x/n).toFixed(1)+'%':'—'
const join=(a,f)=>a.map(f).join('')
const labels={original:'Original',last:'Last',shuffle:'Shuffle',half:'Half',WideTime:'Wide Time',WideNear:'Wide Near'}
const groups={old:'Old questions',first:'First question per old target',newer:'Newer targets',two:'Two sources',three:'Three sources',four:'Four sources'}
const segment=(css,n,total)=>'<i class="'+css+'" style="width:'+(total?100*n/total:0)+'%"></i>'
const old=orders.map(k=>places[k].old.Bound.kept)
const full=places.original.cost.Flat.total
const maxWork=Math.max(...orders.map(k=>places[k].cost.Bound.total))
const spread=x=>Math.min(...x)===Math.max(...x)?String(x[0]):Math.min(...x)+' to '+Math.max(...x)
$('headline').textContent='A full scan found the right passage for 580 old questions. The capped graph, Bound, kept '+
 spread(old)+' of these hits per order. The same '+common.old.Bound.kept+' survived all four orders.'
$('decision').textContent='Bound '+(passed?'passed':'missed')+' the per-order test. Each build had to keep at least 522 hits and use fewer than '+
 fmt(full)+' comparisons including searches. Its highest total was '+fmt(maxWork)+'. The common count is a separate stability measure.'
let group='old',method='Bound'
for(const [g,text] of Object.entries(groups))$('group').add(new Option(text+' · '+places.original[g].queries,g))
function table(id,title,headers,rows){
 $(id).innerHTML='<table aria-label="'+title+'"><thead><tr>'+join(headers,k=>'<th scope="col">'+k+'</th>')+
  '</tr></thead><tbody>'+join(rows,([k,...values])=>'<tr><th scope="row">'+labels[k]+'</th>'+join(values,v=>'<td>'+fmt(v)+'</td>')+
  '</tr>')+'</tbody></table>'
}
function matrix(){
 const f=places.original[group],n=f.Flat.all
 $('base').textContent='Flat found every required passage on '+n+' of '+f.queries+' questions. '+
   (n===1?'The grid follows that one success.':n?'The grid follows those '+n+' successes.':
   'With no complete Flat hits, retention is undefined. Inspect partial hits below.')+
   (group==='first'?' This subset counts each old target once.':'')
 $('matrix').innerHTML='<div class="line"><span>Method</span>'+join(orders,k=>'<span>'+labels[k]+'</span>')+
  '<span>All 4</span></div>'+join(methods,m=>{
   const all=common[group][m].kept
   return '<div class="line"><button data-method="'+m+'">'+(labels[m]||m)+'</button>'+join([...orders,'every'],k=>{
    const x=k==='every'?all:places[k][group][m].kept
    return '<div title="'+pct(x,n)+'">'+(n?x:'—')+'<div class="track">'+segment('always',all,n)+segment('some',x-all,n)+'</div></div>'
   })+'</div>'
  })
 inspect()
}
function inspect(){
 for(const b of $('matrix').querySelectorAll('button')){
   const active=b.dataset.method===method
   b.setAttribute('aria-pressed',active)
   b.parentNode.classList.toggle('selected',active)
 }
 const n=places.original[group].Flat.all,a=common[group][method],name=labels[method]||method
 $('title').textContent=name+' · '+groups[group]
 $('change').textContent=n?a.kept+' of '+n+' reference '+(n===1?'hit':'hits')+' survived all four orders ('+pct(a.kept,n)+'). '+
   (a.union-a.kept)+' survived one to three orders and '+a.hist[0]+' survived none.':
   'There are no complete reference hits in this group. The table shows the available evidence.'
 $('hist').innerHTML=n?join(a.hist,(x,i)=>'<div><b>'+x+'</b><span>'+i+(i===1?' order':' orders')+
  '</span><div class="track">'+segment(i===4?'always':'some',x,n)+'</div></div>'):''
 const ci=group==='old'
 table('evidence','Evidence by order',['Order','Kept','Lost','Gained','All / '+places.original[group].queries,
    'Any / '+places.original[group].queries,...(ci?['Kept · 95% interval']:[])],
   orders.map(k=>{
    const v=places[k][group][method]
    return [k,v.kept,v.lost,v.gained,v.all,v.any,...(ci?[v.ci.map(x=>pct(x,1)).join(' to ')]:[])]
   }))
 $('interval').textContent=ci?'Intervals for each retained share use 20,000 paired resamples of 43 source articles.':''
}
function costs(){
 const m=$('graph').value,paid=$('include').checked
 const value=c=>paid?c.total:c.queries
 const max=Math.max(full,...orders.map(k=>value(places[k].cost[m])))
 $('buildLegend').hidden=!paid
 $('budget').innerHTML=join([...orders,'flat'],k=>{
   const c=k==='flat'?places.original.cost.Flat:places[k].cost[m]
   return '<div class="bill"><b>'+(labels[k]||'Flat')+'</b><div class="track">'+
     (paid?segment('writes',c.build,max):'')+segment('search',c.queries,max)+'</div><span>'+fmt(value(c))+'</span><span>'+pct(value(c),full)+'</span></div>'
 })
 $('billNote').textContent=(paid?'Totals include construction and endpoint search.':'Search-only view excludes all writes. The decision includes them.')+
  ' Flat scores 131,072 passages per query. H32, Cut and Same use the same original graph within each order.'
 table('cost','Endpoint work',['Order','Writes','Searches','Total','% of Flat'],orders.map(k=>{
  const c=places[k].cost[m]
  return [k,c.build,c.queries,c.total,pct(c.total,full)]
 }))
}
$('matrix').onclick=e=>{
 const b=e.target.closest('.line')?.querySelector('button')
 if(!b)return
 method=b.dataset.method
 inspect()
 if(method!=='Flat'&&places.original.cost[method]){$('graph').value=method;costs()}
}
$('group').onchange=()=>{group=$('group').value;matrix()}
$('graph').onchange=()=>{method=$('graph').value;inspect();costs()}
$('include').onchange=costs
matrix()
costs()
</script></html>"""


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python page.py OUT")
    out = Path(sys.argv[1])
    data = json.dumps(load(out), separators=(",", ":"), allow_nan=False)
    (out / "index.html").write_text(HTML.replace("DATA", data.replace("<", r"\u003c")), encoding="utf-8")
