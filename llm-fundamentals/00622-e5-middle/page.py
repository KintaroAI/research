"""F622 offline report. Include counts and session positions, never question text."""
import json
from pathlib import Path
import runpy
import sys


ARMS = ("A", "H", "P")
TITLES = runpy.run_path(str(Path(__file__).resolve().parents[1]/"00615-e5-short/page.py"))["TITLES"]


def check(ok, label):
    if not ok:
        raise ValueError(label)


def take(row, names):
    return {key:row[key] for key in names.split()}


def cases(out, scores):
    records = []
    for item in json.loads((out/"changes.json").read_text()):
        row = take(item, "case support")
        support = set(row["support"])
        check(support and len(support)==len(row["support"]) and
              all(type(k) is int and k>0 for k in support), "invalid support")
        for a in ARMS:
            route = row[a] = take(item["arms"][a], "ranking win survive best")
            ids = route["ranking"]
            check(len(set(ids))==len(ids)<=4 and all(type(k) is int and k>0 for k in ids)
                  and route["win"]==(support <= set(ids)), (a,"invalid ranking"))
            for kind in ("survive","best"):
                s = route[kind]
                check(len(s)==3 and all(x in (True,False) for x in s) and s[0]>=s[1]>=s[2],
                      (a,"invalid path"))
            check(route["survive"][-1]>=route["win"] and
                  all(x>=y for x,y in zip(route["survive"],route["best"])), (a,"missing source"))
        check(all(row["H"][k][:2]==row["P"][k][:2] for k in ("survive","best")),
              "earlier decisions changed")
        records.append(row)
    check(len(records)==len({r["case"] for r in records})==470 and
          sum(len(r["support"])==1 for r in records)==170 and
          sum(len(r["support"])>4 for r in records)==14, "eligible cases")
    for a in ARMS:
        t = scores[a]
        check(sum(r[a]["win"] for r in records)==t["all"]==t["single"]+t["multi"] and
              sum(r[a]["win"] for r in records if len(r["support"])==1)==t["single"] and
              sum(bool(set(r["support"]) & set(r[a]["ranking"])) for r in records)==t["any"],
              (a,"LongMemEval counts"))
        for j,k in enumerate(("top","middle","visited")):
            check(sum(r[a]["survive"][j] for r in records)==t["survival"][k], (a,k))
    losses = [r for r in records if r["A"]["win"] and not r["H"]["win"]]
    check(len(losses)==10 and sum(r["H"]["best"][1:] == [True,False] for r in losses)==7
          and sum(r["H"]["win"] and not r["A"]["win"] for r in records)==5, "F621 groups")
    return records


def payload(out):
    metrics = json.loads((out/"open.json").read_text())
    memory = metrics["primary"]["arms"]
    test = json.loads((out/"transfer.json").read_text())["arms"]
    check((memory["A"]["all"],memory["H"]["all"],test["A"]["complete"],test["H"]["complete"])
          ==(388,383,7703,7888), "F621 references")
    check(test["P"]["direct16"]==[test["A"]["direct16"][0],test["H"]["direct16"][1],
                                   test["A"]["direct16"][2]] and
          test["P"]["route"][:2]==test["H"]["route"][:2], "SQuAD stages")
    records = cases(out,memory)
    result = dict(records=records, memory={}, articles={}, panels=[])
    for a in ARMS:
        result["memory"][a] = take(memory[a], "all any single multi reads mean_total_build_ms "
                                   "mean_build_ms p50_ms p95_ms mean_returned_bytes "
                                   "mean_summary_bytes mean_leaf_bytes")
        result["articles"][a] = take(test[a], "route complete first peak direct16")
    for b in ("A","H"):
        for key,values,field,ci,pair in (
            ("memory",memory,"all","net_ci95",memory["P"]["vs"][b]),
            ("articles",test,"complete","ci95_pp",test["P"]["vs_"+b])):
            check(pair["gained"]-pair["lost"]==values["P"][field]-values[b][field], (b,key))
            if key=="memory":
                check(pair["gained"]==sum(r["P"]["win"] and not r[b]["win"] for r in records),
                      (b,"paired outcomes"))
            result[key][b]["vs"] = [pair["gained"],pair["lost"],*pair[ci]]
    for group,panels in metrics["panels"].items():
        for panel in panels:
            label = TITLES[panel["dataset"]]
            if panel["scale"] != "mixed":
                label += f' · {panel["scale"]:,} records'
            if group=="copy":
                label += " · copy reader"
            fields = "all any first reads"+(" em_all" if group=="copy" else "")
            values = {a:take(panel["arms"][a],fields) for a in ARMS}
            if group=="fixed":
                for a in ARMS:
                    trial = metrics["damage"][a][str(panel["scale"])]
                    check(trial["intact"]==values[a]["all"],("rotated reference",a))
                    values[a]["rotated"] = trial["damaged"]
            result["panels"].append(dict(label=label, n=panel["n"], arms=values))
    check(len(result["panels"])==len({p["label"] for p in result["panels"]})==25,
          "open task coverage")
    result["panels"].sort(key=lambda p:not p["label"].startswith("LongMemEval"))
    return result


HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>F622 · Learned summaries in the middle</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f6f0;color:#163c40;font:16px/1.5 system-ui,sans-serif}
main{max-width:1120px;margin:auto;padding:2.4rem 4vw 4rem}
.tag{font-size:.78rem;text-transform:uppercase;font-weight:760;color:#27766b;letter-spacing:.13em}
h1,h2,h3{line-height:1.14;letter-spacing:-.033em}
h1{font-size:clamp(2rem,4vw,3.25rem);margin:.4em 0}
h2{font-size:clamp(1.35rem,3vw,1.8rem);margin:1.35em 0 .55em}
h3{font-size:1.05rem;margin:0 0 .5em;letter-spacing:-.015em}
p{max-width:89ch;margin:.6em 0 1em}a,summary{color:#006954}
footer{border-top:1px solid #cfdfd8;padding-top:1rem;margin-top:2rem}
.note,footer,.controls,label,summary{font-size:.92rem;color:#456063}
.controls{display:flex;flex-wrap:wrap;align-items:end;gap:.7rem 1rem;margin:1rem 0}
label,summary{font-weight:650}label{display:grid;gap:.3em;max-width:100%;min-width:0}
select,button{font:inherit;color:inherit;min-width:0;max-width:100%;padding:.55em .68em;
background:white;border:1px solid #90afa4;border-radius:.5rem;cursor:pointer}
button:disabled{cursor:default;opacity:.62}button:hover:enabled{border-color:#007665}
:focus-visible{outline:3px solid #ae531c;outline-offset:3px}
nav{display:flex;gap:.5rem}
.panel{overflow:auto;background:white;border-radius:.74rem;margin:.9rem 0}
table{border-collapse:collapse;white-space:nowrap;font-size:.91rem;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:.6em .7em;text-align:right;border-bottom:1px solid #deebe6}
th:first-child{text-align:left;position:sticky;left:0;background:white}
thead th,thead th:first-child{background:#dfede7}
tr.focal>*{background:#d8f3e9}summary{cursor:pointer;padding:.45rem 0}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.75rem;margin:1em 0}
#overview article{padding:1rem;border-radius:.85rem;background:#133f45;color:white}
#overview strong{color:#adf4d6;font-size:2rem;line-height:1.25}
#overview p{font-size:.94rem;color:#e2f7f1;margin:.6em 0 0}
#groups{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.6rem;margin:1rem 0}
#groups button{text-align:left;padding:.85rem;font-size:.91rem;border:2px solid #d6e4df}
#groups button.active{border-color:#006f5e;background:#e4f8ef}
#groups strong{font-size:1.45rem;display:block;line-height:1.2;margin:.22em 0}
.meter{display:block;height:.38rem;background:#e6ebe6;border-radius:1rem;margin-top:.85em;overflow:hidden}
.meter span{display:block;height:100%;background:#087665}
#example{padding:1.1rem;border-radius:.8rem;background:white;overflow-wrap:anywhere}
#trace{margin-top:.5rem}
#trace article{padding:.8rem;border-radius:.6rem;background:#eff4f1}
#trace article:last-child{background:#dff5ec}
.step{display:flex;justify-content:space-between;align-items:center;gap:.4em;font-size:.9rem;margin:.35em 0}
.chip,.pass,.weak,.miss{padding:.12em .45em;border-radius:.3em;font-weight:650;font-size:.88rem}
.pass,mark{color:#105948;background:#c2eedc}.weak{color:#624004;background:#fee5b4}
.miss{color:#872d19;background:#ffe0d5}.chip{background:white}
.rank{display:flex;flex-wrap:wrap;gap:.32em;margin:.55em 0}
.rank mark{border:1px solid #18815a;background:#bceada;color:#084635}
@media(max-width:890px){#groups{grid-template-columns:1fr 1fr}
 #trace{grid-template-columns:1fr}main{padding-top:1.5rem}}
@media(max-width:670px){.grid{grid-template-columns:1fr}
 #overview article{padding:.85rem}#groups button{font-size:.86rem;padding:.62rem}
 #overview strong{font-size:1.65rem}#example{padding:.8rem}
 td,th{font-size:.88rem;padding:.47em}th:first-child{white-space:normal;min-width:86px}
 label{flex:1 1 12rem}}
</style>
<main>
<div class="tag">F622 &nbsp; / &nbsp; Associative memory</div>
<h1>Learned summaries in the middle</h1>
<p>Can averaging at the last choice save a strong passage? The new search <b>P</b> keeps the hybrid’s
exact decisions for groups of eight and four. Only the scores used to select pairs change.</p>
<div id="overview" class="grid"></div>
<p id="goal"></p>
<div id="methods" class="panel"></div>
<p class="note">Each row shows the scoring method in search order. H and P both build their groups of four
from learned pairs. For the last decision P scores a separate set of averaged pairs built directly
from original windows. All three rank up to 16 original passages and return up to four sessions.</p>

<h2>What happened to the hybrid’s wins and losses?</h2>
<p>Against A, the hybrid H lost ten questions and gained five. In seven of the ten losses,
choosing pairs dropped at least one of A’s best supporting passages. Select a group to inspect it.</p>
<div id="groups"></div>
<p id="balance"></p>
<div class="controls">
<label>Show questions<select id="kind"></select></label>
<label>Question ID<select id="question"></select></label>
<nav aria-label="Move between questions"><button id="back">← Previous</button><button id="next">Next →</button></nav>
</div>
<p class="note" id="subset" aria-live="polite"></p>
<section id="example" aria-live="polite">
<h3 id="caption"></h3>
<div id="trace" class="grid"></div>
<div id="outcome"></div>
</section>
<p class="note"><b>All best</b> means every required session still has a top-scoring passage
from A’s own final candidates. <b>All sessions</b> means every session remains but at least
one lacks such a passage, including when A never visited it. <b>Missing</b> means at least one session
has disappeared. Green outlined numbers mark required sessions in the final ranking, best first.</p>

<h2>Retrieving evidence from conversations</h2>
<div class="panel" id="primary"></div>
<p class="note">LongMemEval S counts 470 questions with supporting sessions, including 14 that
require more than four. We charge work on all 500 requests. These measures track evidence retrieval.
The questions that inspired this experiment cannot confirm performance on new histories.</p>
<label>Track through the three choices<select id="metric">
<option value="survive">Every supporting session</option>
<option value="best">A’s strongest visited passage per session</option>
</select></label>
<div class="panel" id="stages"></div>
<p class="note">The last column counts successful retrievals after ranking. A session can still
reach the final four through a weaker passage.</p>
<details><summary>Break down results by number of required sessions</summary>
<div class="panel" id="sizes"></div>
</details>

<h2>Does the change transfer to articles?</h2>
<div class="panel" id="articles"></div>
<p class="note">On 8,439 held-out SQuAD questions, an answer window must be in the final four.
Each request uses 240 comparisons. The earlier columns track how often that window
survives pruning from 1,024 to 256, 64 and 16 candidates.</p>

<h2>Paired changes for P</h2>
<div class="panel" id="pairs"></div>
<p class="note">Gain and loss counts use the same questions for each method. The 95% intervals
use 20,000 paired resamples of questions for conversations and articles for SQuAD. Article
intervals are in percentage points. An interval that includes zero leaves the direction uncertain.</p>
<details><summary>Construction and cached lookup costs</summary>
<div class="panel" id="cost"></div>
<p class="note">Times are in milliseconds on LongMemEval S. Total build time includes preparation,
ordering and all summary work. Both H and P pay for two sets of summaries. Cached lookup excludes
embedding and diagnostic checks. All methods still compare the query to every top summary.</p>
<div class="panel" id="vectors"></div>
<p class="note">Average vector storage per history excludes model weights, temporary arrays,
ordering and source text. A and P retain double precision for the pair vectors.</p>
</details>
<details><summary>Compare open tasks at four results</summary>
<label>Task and archive size<select id="panel"></select></label>
<div class="panel" id="extras"></div>
<p class="note">All counts every required record. Any needs at least one. Only the synthetic
copy task checks a reader for an exact answer with complete evidence. Rotated counts
retrievals after switching the questions in the fixed NoLiMa control.</p>
</details>
<footer>One frozen Transformer · Reused open tasks · No new training ·
<a href="../../exp_00621/001_repairs/index.html">Earlier comparison F621</a></footer>
</main>
<script>
const {records,memory,articles,panels}=PAYLOAD
const $=id=>document.getElementById(id)
const names={A:'A · Mean',H:'H · Hybrid',P:'P · Middle only'}
const arms=Object.keys(names)
const count=x=>x.toLocaleString('en-US')
const signed=(x,d=0)=>(x>0?'+':'')+x.toFixed(d)
const sum=(rows,test)=>rows.reduce((t,r)=>t+Number(test(r)),0)
const cells=(xs,fn)=>xs.map(fn).join('')
const verdict=(a,b)=>a.win===b.win?(a.win?'Both found it':'Both missed'):(a.win?'Recovered':'Lost')
function table(id,caption,headers,rows){
 $(id).innerHTML='<table aria-label="'+caption+'"><thead><tr>'+
   cells(headers,h=>'<th scope="col">'+h+'</th>')+'</tr></thead><tbody>'+
   cells(rows,([key,...values])=>'<tr class="'+(key===names.P?'focal':'')+'"><th scope="row">'+key+'</th>'+
    cells(values,v=>'<td>'+v+'</td>')+'</tr>')+'</tbody></table>'
}
function compare(){
 const p=memory.P, t=articles.P
 const targets=[p.all>=390,p.reads<133692,t.complete>7703]
 $('overview').innerHTML=cells([
  ['All sessions found',p.all,' / 470',signed(p.all-memory.A.all)+' vs A · '+signed(p.all-memory.H.all)+' vs H'],
  ['Vector comparisons',count(p.reads),'', 'Across 500 requests'],
  ['Answer windows found',count(t.complete),' / 8,439',signed(t.complete-articles.A.complete)+' vs A · '+signed(t.complete-articles.H.complete)+' vs H']
 ],([title,n,k,desc],i)=>'<article><h3>'+title+'</h3><strong>'+n+'</strong>'+k+
      '<p>'+desc+'<br>'+(targets[i]?'Target met':'Target missed')+'</p></article>')
 $('goal').textContent='P met '+targets.filter(Boolean).length+' of 3 targets. We wanted at least 390 complete conversation returns, fewer than 133,692 comparisons and more than 7,703 successful article searches.'
 table('methods','Scores used in search order',['Method','Groups of 8','Groups of 4','Pairs'],
  arms.map(a=>[names[a],'Mean',a==='A'?'Mean':'Transformer',a==='H'?'Transformer':'Mean']))
 table('primary','LongMemEval S evidence at four',['Method','All /470','One /170','Several /300','Any /470','Comparisons'],
  arms.map(a=>{const s=memory[a];return [names[a],s.all,s.single,s.multi,s.any,count(s.reads)]}))
 const sizes=[1,2,3,4,5].map(n=>records.filter(r=>Math.min(r.support.length,5)===n))
 table('sizes','Required sessions',['Method','One','Two','Three','Four','Five or more'],
  arms.map(a=>[names[a],...sizes.map(group=>sum(group,r=>r[a].win)+' / '+group.length)]))
 table('cost','Cached CPU times and returned bytes',['Method','Summaries','Total build','Lookup p50','Lookup p95','Bytes returned'],
  arms.map(a=>{const s=memory[a];return [names[a],...[s.mean_build_ms,s.mean_total_build_ms,s.p50_ms,s.p95_ms].map(x=>x.toFixed(3)),
    count(Math.round(s.mean_returned_bytes))]}))
 table('vectors','Mean storage per history',['Method','Leaf MiB','Summary MiB','Total MiB'],
  arms.map(a=>{const s=memory[a],x=s.mean_leaf_bytes,y=s.mean_summary_bytes
   return [names[a],...[x,y,x+y].map(v=>(v/1048576).toFixed(2))]}))
 table('articles','Survival of the SQuAD answer window',['Method','256 left','64 left','16 left','Final four','First'],
  arms.map(a=>[names[a],...[...articles[a].route,articles[a].complete,articles[a].first].map(count)]))
 const rows=[]
 for(const [label,result,unit,d] of [['Conversations',memory,'questions',0],['Articles',articles,'pp',2]]){
  for(const b of ['A','H']){
   const [won,lost,lo,hi]=result[b].vs
   rows.push([label+' vs '+b,won,lost,signed(won-lost),signed(lo,d)+' to '+signed(hi,d)+' '+unit])
  }
 }
 table('pairs','Gains and losses for middle-only scoring',['P compared with','Gained','Lost','Net cases','95% interval'],rows)
}
function survival(){
 const mode=$('metric').value
 table('stages','Passage or session survival',['Method','Groups of 8','Groups of 4','Pairs','All in final four'],
  arms.map(a=>[names[a],...[0,1,2].map(i=>sum(records,r=>r[a][mode][i])),memory[a].all]))
}
function tasks(){
 const panel=panels[$('panel').selectedIndex]
 const copy='em_all' in panel.arms.A, rotated='rotated' in panel.arms.A
 table('extras','Evidence by task',['Method','All /'+count(panel.n),'Any','First','Comparisons',
   ...(copy?['Copy']:[]),...(rotated?['Rotated']:[])],
  arms.map(a=>{const r=panel.arms[a];return [names[a],r.all,r.any,r.first,count(r.reads),
   ...(copy?[r.em_all]:[]),...(rotated?[r.rotated]:[])]}))
}

const lost=records.filter(r=>r.A.win&&!r.H.win)
const gained=records.filter(r=>!r.A.win&&r.H.win)
const hit=records.filter(r=>r.A.win&&r.H.win)
const miss=records.filter(r=>!r.A.win&&!r.H.win)
const late=lost.filter(r=>r.H.best[1]&&!r.H.best[2])
const newWins=miss.filter(r=>r.P.win)
const newLosses=hit.filter(r=>!r.P.win)
const buckets=[
 ['Hybrid losses',lost,'recovered by P'],
 ['At pair selection',late,'of those losses recovered'],
 ['Hybrid gains',gained,'kept by P'],
 ['Earlier agreements',[...hit,...miss],'changed by P'],
 ['New gains after two misses',newWins],['New losses after two wins',newLosses],
 ['Every change from H',records.filter(r=>r.P.win!==r.H.win)],['All supported questions',records]]
let rows=[],position=0
function groups(){
 const changed=newWins.length+newLosses.length
 buckets.forEach(([label,items,description],i)=>{
  const option=new Option(label+' ('+items.length+')',i)
  option.disabled=!items.length
  $('kind').add(option)
  if(!description)return
  const n=i===3?changed:sum(items,r=>r.P.win)
  const button=document.createElement('button')
  button.innerHTML='<b>'+label+'</b><strong>'+n+' / '+items.length+'</strong>'+description+
    '<span class="meter"><span style="width:'+100*n/items.length+'%"></span></span>'
  button.onclick=()=>{$('kind').value=i;filter()}
  $('groups').append(button)
 })
 $('balance').textContent='Across the '+(hit.length+miss.length)+' earlier agreements, P found all evidence on '+
  newWins.length+' of '+miss.length+' shared misses and lost '+newLosses.length+' of '+hit.length+
  ' shared wins. Across all 470 questions the net change from H was '+signed(memory.P.all-memory.H.all)+'.'
}
function filter(){
 const k=Number($('kind').value)
 rows=buckets[k][1]
 const field=$('question')
 field.replaceChildren()
 rows.forEach((r,i)=>field.add(new Option((i+1)+' · '+r.case+' · '+verdict(r.P,r.H),i)))
 Array.from($('groups').children).forEach((el,i)=>{
  el.classList.toggle('active',k===i)
  el.setAttribute('aria-pressed',String(k===i))
 })
 $('subset').textContent='Out of '+rows.length+' in this group, P kept A’s best passages for every required session in '+
  sum(rows,r=>r.P.best[2])+' and returned all required sessions in '+sum(rows,r=>r.P.win)+'.'
 show(0)
}
function show(i){
 position=i
 const r=rows[i]
 $('question').selectedIndex=i
 $('back').disabled=i===0
 $('next').disabled=i===rows.length-1
 $('caption').textContent=(i+1)+' of '+rows.length+' · '+r.case+' · Required '+r.support.join(', ')
 $('trace').innerHTML=cells(arms,a=>{
  const t=r[a]
  const stages=cells(['Groups of 8','Groups of 4','Pairs'],(stage,j)=>{
   const [style,label]=!t.survive[j]?['miss','Missing']:t.best[j]?['pass','All best']:['weak','All sessions']
   return '<div class="step">'+stage+'<span class="'+style+'">'+label+'</span></div>'
  })
  const rank=cells(t.ranking,k=>r.support.includes(k)?'<mark class="chip">'+k+'</mark>':'<span class="chip">'+k+'</span>')
  return '<article><h3>'+names[a]+'</h3>'+stages+'<div class="rank">'+(rank||'Empty')+'</div>'+
   '<b>'+(t.win?'Complete':'Missing '+r.support.filter(k=>!t.ranking.includes(k)).join(', '))+'</b></article>'
 })
 const first=!r.P.survive[0]?'the top selection':!r.P.survive[1]?'the middle selection':
  !r.P.survive[2]?'pair selection':'final ranking'
 const hint=r.support.length>4?'More than four sessions are required, beyond the return limit.':
  r.P.win?'P returned every required session.':'P first lost a required session at '+first+'.'
 $('outcome').textContent=(r.P.win===r.H.win?'H and P agree. ':r.P.win?'P recovered a miss by H. ':'P lost a win by H. ')+hint
}
$('kind').onchange=filter
$('question').onchange=()=>show($('question').selectedIndex)
$('back').onclick=()=>show(position-1)
$('next').onclick=()=>show(position+1)
$('metric').onchange=survival
$('panel').onchange=tasks
panels.forEach((p,i)=>$('panel').add(new Option(p.label,i)))
compare()
groups()
$('kind').value='1'
filter()
survival()
tasks()
</script></html>"""


if __name__=="__main__":
    if len(sys.argv)!=2:
        sys.exit("usage: python page.py OUT")
    out = Path(sys.argv[1])
    raw = json.dumps(payload(out),separators=(",",":"),allow_nan=False)
    (out/"index.html").write_text(HTML.replace("PAYLOAD",raw.replace("<",r"\u003c")),encoding="utf-8")
