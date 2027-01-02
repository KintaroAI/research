"""F632. Build a portable explanation using only the scored aggregate data."""
import json
from pathlib import Path
import sys


END = "131072"
ORDERS = ("original", "last", "shuffle", "half")
METHODS = ("Dual", "WideTime", "WideNear", "Time", "Near")
GROUPS = ("old", "first", "newer")


def read_summary(folder):
    source = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    end = {o: source["orders"][o][END] for o in ORDERS}
    stability = source["stability"]
    for group in GROUPS:
        total = end["original"][group]["Flat"]["all"]
        for name in METHODS:
            before = end["original"][group][name]["kept"]
            for order in ORDERS[1:]:
                after = end[order][group]
                pair = stability[group][name][order]
                if (pair["both"] + pair["lost"] != before
                        or pair["both"] + pair["gained"] != after[name]["kept"]
                        or before + pair["gained"] + pair["neither"] != total
                        or after["Flat"]["all"] != total):
                    raise ValueError(f"Unmatched placement results for {group} {name} {order}")
    return dict(end=end, stability=stability, decision=source["decision"])


HTML = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>F632 · Two paths or one wider search?</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f7f6f1;color:#172e39;font:16px/1.48 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(982px,93%);margin:auto;padding:2rem 0 3rem}
header{border-bottom:1px solid #cbd4d4;padding-bottom:1.15rem}
header>span{font-size:.8rem;letter-spacing:.1em;text-transform:uppercase;font-weight:760;color:#076557}
h1,h2{letter-spacing:-.033em;line-height:1.15;margin:.34em 0}
h1{font-size:clamp(1.9rem,4.8vw,2.8rem)}
h2{font-size:clamp(1.38rem,3.3vw,1.7rem);margin-top:1.3em}
p{max-width:93ch;margin:.6rem 0}
#headline{font-size:1.1rem;font-weight:650}
small,.note,footer{color:#4b626a;font-size:.92rem}
#test{display:flex;flex-wrap:wrap;gap:.54rem;margin:.85rem 0}
#test span{font-size:.91rem;padding:.42rem .68rem;border-radius:.46rem;font-weight:660}
summary{font-weight:680;color:#075950;cursor:pointer;margin:.55rem 0}
.pass{color:#07584a;background:#d1eade}
.miss{color:#813c17;background:#fbe5cf}
label,.row{display:flex;gap:.6rem;align-items:center;flex-wrap:wrap}
label{font-weight:670;font-size:.91rem;margin:.8rem 0}
button,select{font:inherit;cursor:pointer;background:white;color:inherit;max-width:100%;
 border:1px solid #a7babb;border-radius:.45rem;padding:.5rem .64rem}
button:hover,select:hover{border-color:#1a514d}
:focus-visible{outline:3px solid #a34616;outline-offset:2px}
.panel{background:white;border:1px solid #d7dedc;border-radius:.83rem;margin:.8rem 0}
#matrix{padding:.6rem}
.line{display:grid;grid-template-columns:7.6rem repeat(4,minmax(0,1fr));align-items:center;gap:.55rem;
 text-align:center;font-weight:650;font-size:.95rem;padding:.32rem .12rem}
.line:first-child{color:#49616c;font-size:.9rem}
.line:not(:first-child){cursor:pointer}
.line:not(:first-child):hover{background:#f5f8f7}
.line:nth-child(5){border-top:1px dashed #bfcfce;padding-top:.65rem;margin-top:.34rem}
.line button{min-height:2.55rem;padding:.4rem .15rem}
.line [aria-pressed=true]{background:#124b4b;color:white;border-color:#124b4b}
.track{height:.52rem;background:#edf0ee;border-radius:2rem;overflow:hidden;margin-top:.22rem}
.track span{height:100%;display:block;background:#748997;border-radius:2rem}
.picked .track span{background:#007765}
#paired{display:grid;gap:.72rem;grid-template-columns:repeat(3,minmax(0,1fr))}
article.panel{margin:0;padding:.92rem}
.row{justify-content:space-between}
.row b{font-size:1.06rem}
.stack{display:flex;overflow:hidden;border-radius:.5rem;height:1.42rem;margin:.65rem 0}
.stack i,.key{background:var(--tone)}
.key{width:.77em;height:.77em;display:inline-block;border-radius:.18em;margin-right:.48rem}
article .row{font-size:.94rem;margin:.24rem 0}
#stable{padding:.82rem 1rem;background:#e1ebe7;max-width:none;border-radius:.63rem}
#cost,#contrast{overflow:auto}
table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap;font-size:.91rem}
th,td{padding:.54rem .65rem;border-bottom:1px solid #dce4e2}
th:first-child{position:sticky;left:0;background:white;text-align:left}
thead th,thead th:first-child{background:#e3ebe8}
tr:last-child>*{border-bottom:0}
tr.active>*,tr.active th:first-child{background:#d7eee4;color:#064a42}
footer{border-top:1px solid #cbd4d4;margin-top:1.4rem;padding-top:.8rem}
@media(max-width:805px){
 main{padding-top:1.25rem}
 #matrix{padding:.44rem}
 .line{grid-template-columns:5.9rem repeat(4,minmax(0,1fr));gap:.34rem;font-size:.89rem}
 #paired{grid-template-columns:1fr}
 article.panel{padding:.75rem}
 .counts{display:grid;grid-template-columns:1fr 1fr;column-gap:1.26rem}
 .counts .row{font-size:.89rem}
}
@media(max-width:475px){
 #matrix{padding:.28rem}
 .line{grid-template-columns:4.7rem repeat(4,minmax(0,1fr));gap:.25rem;font-size:.82rem}
 .line:first-child{font-size:.72rem}
 .line button{font-size:.76rem}
 .counts{column-gap:.85rem}
 .counts .row{font-size:.82rem;gap:.2rem}
}
</style>
<main>
<header>
<span>F632 · 131,072 windows · Top four</span>
<h1>Two paths or one wider search?</h1>
<p id="headline"></p>
<div id="test"></div>
<p class="note">The primary test requires Dual to beat both wider searches in the original order,
with both paired 95% lower bounds above zero. Robustness also requires no reversal across
three other orders. The separate access target is 522 of 580 exact hits.</p>
<details id="pairedTest" hidden><summary>Inspect the original paired test</summary>
<div id="contrast" class="panel"></div>
<small>Gains and losses compare Dual with each wider search on the same original old exact hits.
Intervals use 20,000 paired resamples by article. Differences are in percentage points.</small></details>
</header>

<h2>Move the passages, keep the questions</h2>
<p>Time pairs passages in arrival order. Near pairs the oldest waiting passage with its closest available neighbor.
Dual searches both trees and merges the four best results from each by score.
Each wider search spends the same comparison budget on one tree.</p>
<label>Question set<select id="group">
<option value="old">All old questions</option><option value="first">First question per old target</option>
<option value="newer">Newer targets</option></select></label>
<p id="base"></p>
<p class="note" id="common"></p>
<div id="matrix" class="panel" role="group" aria-label="Retained exact hits by order. Select a method to inspect its losses."></div>
<p class="note">The top three methods spend the same work. Time and Near alone each spend half.
Select a row to trace which hits survive. Bar lengths show the share of exact hits kept.</p>
<p class="note">Originally the old passages were together in the first 1,024 windows. <b>Last</b> moves that block to the end.
<b>Shuffle</b> permutes the entire archive. <b>Halves</b> exchanges the two halves of that shuffle.
All four runs use the same original passage IDs.</p>

<h2 id="pairTitle"></h2>
<p id="stable" aria-live="polite"></p>
<div id="paired"></div>
<p class="note">Each comparison starts from the original order. Both means the same question succeeded in both orders.
Lost and gained count changes in opposite directions among the exact hits. Neither means a miss in both.
These are repeated measurements on the same questions.</p>
<details id="rotation" hidden><summary>Compare earlier and later positions for each dispersed target</summary>
<p id="late"></p></details>

<h2>What does equal work buy?</h2>
<label>Insertion order<select id="order"><option value="original">Original</option><option value="last">Last</option>
<option value="shuffle">Shuffle</option><option value="half">Halves</option></select></label>
<p id="shared"></p>
<div id="cost" class="panel"></div>
<p class="note">The total includes summaries and original windows. Distinct counts original addresses reached before the
top four are chosen. The same address can be scored in both trees. Means and median search times cover all endpoint
requests in the selected order. Dual timing includes merging the two lists.</p>
<footer>Frozen E5 · Retrieval of evidence only · The changes in order can affect age, neighbors and tree boundaries together.</footer>
</main>
<script>
const {end,stability,decision}=PAYLOAD
const $=id=>document.getElementById(id)
const labels={Dual:'Dual',WideTime:'Wide Time',WideNear:'Wide Near',Time:'Time',Near:'Near'}
const titles={original:'Original',last:'Last',shuffle:'Shuffle',half:'Halves'}
const methods=Object.keys(labels),orders=Object.keys(titles)
const join=(a,f)=>a.map(f).join('')
const fmt=(n,d=0)=>n.toLocaleString('en-US',{maximumFractionDigits:d})
const percent=(n,d)=>100*n/d+'%'
const old=end.original.old,work=end.original.cost
const wide=['WideTime','WideNear']
if(wide.every(m=>old[m].to_dual&&old[m].dual_delta?.ci95)){
 $('pairedTest').hidden=false
 $('contrast').innerHTML='<table aria-label="Dual minus each wider search"><thead><tr>'+
   join(['Dual vs','Shared hits','Gains','Losses','Difference','95% interval'],k=>'<th scope="col">'+k+'</th>')+
   '</tr></thead><tbody>'+join(wide,m=>{
    const q=old[m].to_dual
    return '<tr><th scope="row">'+labels[m]+'</th>'+join([q.both,q.gained,q.lost,
      fmt(100*(q.gained-q.lost)/old.Flat.all,1),old[m].dual_delta.ci95.map(v=>fmt(v*100,1)).join(' to ')],
      v=>'<td>'+v+'</td>')+'</tr>'
   })+'</tbody></table>'
}
let chosen='Dual'
$('headline').textContent='At '+fmt(work.Dual.reads)+' comparisons per lookup, Dual kept '+old.Dual.kept+' of '+old.Flat.all+
 ' old exact hits. Wide Time kept '+old.WideTime.kept+' and Wide Near kept '+old.WideNear.kept+' in the same original order.'
$('test').innerHTML=join([['primary','Paired test'],['robust','Robustness'],['access','Access target']],
 ([k,label])=>'<span class="'+(decision[k]?'pass':'miss')+'">'+label+' · '+(decision[k]?'met':'missed')+'</span>')
const status=[['both','Both','#17625e'],['lost','Lost','#c65422'],['gained','Gained','#447ab7'],['neither','Neither','#bbc8ce']]
function compare(){
 const g=$('group').value,b=end.original[g],total=b.Flat.all
 $('base').textContent='A full scan found the target in its top four on '+total+' of '+b.queries+
 ' questions. Each column tracks those same '+total+' hits.'+(g==='first'?' Each question here has a different target address.':
  g==='old'?' Several questions can point to the same passage.':'')
 const common=b.Time.kept+b.Near.kept-b.Dual.kept
 $('common').textContent='In the original order, Time alone found '+(b.Time.kept-common)+
  ' exact hits that Near missed. Near found '+(b.Near.kept-common)+' that Time missed. They shared '+
  common+' hits, giving Dual '+b.Dual.kept+' in total.'
 $('matrix').innerHTML='<div class="line"><span>Method</span>'+join(orders,o=>'<span>'+titles[o]+'</span>')+'</div>'+
   join(methods,m=>'<div class="line"><button data-method="'+m+'">'+labels[m]+'</button>'+join(orders,o=>{
    const n=end[o][g][m].kept
    return '<div title="'+labels[m]+' · '+titles[o]+' · '+n+' of '+total+'">'+n+
      '<div class="track"><span style="width:'+percent(n,total)+'"></span></div></div>'
   })+'</div>')
 trace()
}
function trace(){
 const g=$('group').value,s=stability[g][chosen],b=end.original[g],total=b.Flat.all
 for(const button of $('matrix').querySelectorAll('button')){
  const selected=button.dataset.method===chosen
  button.setAttribute('aria-pressed',selected)
  button.parentNode.classList.toggle('picked',selected)
 }
 $('pairTitle').textContent=labels[chosen]+' · Which hits change?'
 $('stable').innerHTML='<b>'+s.every+' of '+total+'</b> exact hits survived all four orders. '+
    (s.ever-s.every)+' survived one to three orders and '+(total-s.ever)+' survived none.'
 $('rotation').hidden=!s.early_to_late
 if(s.early_to_late){
    const t=s.early_to_late
    $('late').textContent='In Shuffle and Halves, every target appears once in each half. Following each from its earlier to its later position, '+
     labels[chosen]+' retained '+t.both+' both times, lost '+t.lost+', gained '+t.gained+' and missed '+t.neither+' both times.'
 }
 $('paired').innerHTML=join(orders.slice(1),o=>{
  const p=s[o],delta=p.gained-p.lost
  return '<article class="panel"><div class="row"><b>'+titles[o]+'</b><strong>Net '+(delta>0?'+':'')+delta+'</strong></div>'+
   '<small>'+b[chosen].kept+' → '+end[o][g][chosen].kept+' retained · '+(p.gained+p.lost)+' changed</small>'+
   '<div class="stack" aria-hidden="true">'+join(status,([k,label,c])=>'<i style="--tone:'+c+';width:'+percent(p[k],total)+'"></i>')+'</div>'+
   '<div class="counts">'+join(status,([k,label,c])=>'<div class="row"><span><i class="key" style="--tone:'+c+'"></i>'+label+
    '</span><b>'+p[k]+'</b></div>')+'</div></article>'
 })
 costs()
}
function costs(){
 const c=end[$('order').value].cost,d=c.Dual
 $('shared').textContent='Dual scores '+c.Time.leaves+' originals in Time and '+c.Near.leaves+' in Near. On average, '+
   fmt(d.duplicate_mean,1)+' addresses appear in both paths. Its '+d.leaves+' scores cover '+fmt(d.unique_mean,1)+
   ' distinct originals, compared with '+c.WideTime.leaves+' for each wider search.'
 $('cost').innerHTML='<table aria-label="Per-query work"><thead><tr>'+join(['Method','Total comparisons','Originals scored',
   'Distinct mean','Repeated mean','Child pointers','Median ms'],h=>'<th scope="col">'+h+'</th>')+
   '</tr></thead><tbody>'+join(methods,m=>{
   const v=c[m]
   return '<tr class="'+(m===chosen?'active':'')+'"><th scope="row">'+labels[m]+'</th>'+
    join([fmt(v.reads),v.leaves,fmt(v.unique_mean,1),fmt(v.duplicate_mean,1),fmt(v.child_pointers),fmt(v.ns.p50/1e6,3)],
     x=>'<td>'+x+'</td>')+'</tr>'
  })+'</tbody></table>'
}
$('group').onchange=compare
$('order').onchange=costs
$('matrix').onclick=e=>{
 const button=e.target.closest('.line')?.querySelector('button')
 if(!button)return
 chosen=button.dataset.method
 trace()
}
compare()
</script></html>"""


def main(directory):
    data = json.dumps(read_summary(directory), separators=(",", ":"), allow_nan=False)
    output = HTML.replace("PAYLOAD", data.replace("<", r"\u003c"))
    (directory / "index.html").write_text(output, encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python page.py OUT")
    main(Path(sys.argv[1]))
