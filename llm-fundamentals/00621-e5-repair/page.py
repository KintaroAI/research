"""F621. Build an offline comparison from aggregate results only."""
import json
from pathlib import Path
import runpy
import sys


ARMS = ("A", "C", "H", "L", "M")
TITLES = runpy.run_path(str(Path(__file__).resolve().parents[1]/"00615-e5-short/page.py"))["TITLES"]


def payload(out):
    def load(stem):
        return json.loads((out / (stem+".json")).read_text())

    def take(row, fields):
        return {key:row[key] for key in fields.split()}

    metrics = load("open")
    primary = metrics["primary"]["arms"]
    test = load("transfer")["arms"]
    levels = load("geometry")["arms"]
    fits = load("training")["arms"]
    if (primary["A"]["all"], primary["C"]["all"], test["A"]["complete"],
            test["C"]["complete"]) != (388, 379, 7703, 7743):
        raise ValueError("F619 references changed")
    if (test["A"]["direct16"][2] != test["H"]["direct16"][2] or
            test["C"]["direct16"][:2] != test["H"]["direct16"][:2]):
        raise ValueError("Hybrid level counts changed")

    data = dict(memory={}, articles={}, geometry={}, training={}, panels=[])
    for a in ARMS:
        row, search = primary[a], test[a]
        if row["all"] != row["single"]+row["multi"] or row["singleton"]["n"] != 64:
            raise ValueError(("LongMemEval coverage", a))
        if len(levels[a]) != 3 or levels[a][2]["singletons"] != row["singleton"]["won"]:
            raise ValueError(("Mismatch between singleton checks", a))
        memory = take(row, "all single multi any reads p50_ms p95_ms mean_returned_bytes "
                      "mean_prepare_ms mean_order_ms mean_build_ms mean_total_build_ms")
        memory["singleton"] = take(row["singleton"], "visited median_margin")
        memory["singleton"]["reached_support"] = row["singleton"]["levels"]["pair"]["relevant_opened"]
        memory["tails"] = [take(row["by_tail"][str(i)]["A"], "n candidate") for i in range(8)]
        if sum(x["candidate"] for x in memory["tails"]) != row["all"]:
            raise ValueError(("Incomplete histories",a))
        memory["survival"] = take(row["survival"], "top middle visited full_top full_middle full_visited")
        article = take(search, "complete direct16 route peak")
        for target, results, measure, ci in ((memory,primary,"all","net_ci95"),
                                             (article,test,"complete","ci95_pp")):
            target["vs"] = {}
            for b in ("A","C"):
                if b == a:
                    continue
                delta = (row["vs"][b] if measure == "all" else search["vs_"+b])
                if delta["gained"]-delta["lost"] != target[measure]-results[b][measure]:
                    raise ValueError(("Paired changes", a, b, measure))
                target["vs"][b] = take(delta, "gained lost "+ci)
        data["memory"][a] = memory
        data["articles"][a] = article
        fields = "energy rank score offset corr winner singletons win_top16 win_support median_margin"
        data["geometry"][a] = [take(x, fields) for x in levels[a]]

    for a in ("L","M"):
        fit = take(fits[a], "step initial best seconds parameters")
        history = [take(x,"step mean aux") for x in load(a+"_curve")]
        best = min(history[1:], key=lambda x:x["mean"])
        if (history[0]["step"],history[-1]["step"],best["step"],best["mean"]) != (
                0,4096,fit["step"],fit["best"]):
            raise ValueError(("Checkpoint mismatch",a))
        data["training"][a] = dict(fit,curve=history)

    for group, panels in metrics["panels"].items():
        for p in panels:
            label = TITLES[p["dataset"]]
            if p["scale"] != "mixed":
                label += f' · {p["scale"]:,} records'
            if group == "copy":
                label += " · copy reader"
            fields = "all any first reads" + (" em_all" if group == "copy" else "")
            data["panels"].append(dict(label=label, n=p["n"],
                                      arms={a:take(p["arms"][a],fields) for a in ARMS}))
    if len(data["panels"]) != 25 or len({p["label"] for p in data["panels"]}) != 25:
        raise ValueError("Expected 25 open panels")
    data["panels"].sort(key=lambda p:not p["label"].startswith("LongMemEval"))
    return data


HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>F621 · Three ways to improve recursive search</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f5f6f0;color:#163c40;font:16px/1.5 system-ui,sans-serif}
main{max-width:1140px;margin:auto;padding:2.6rem 3vw 4rem}
.tag{font-size:.78rem;text-transform:uppercase;font-weight:760;color:#27766b;letter-spacing:.13em}
h1,h2,h3{line-height:1.12;letter-spacing:-.037em}
h1{font-size:clamp(2rem,4.4vw,3.3rem);max-width:21em;margin:.45em 0}
h2{font-size:clamp(1.38rem,3.3vw,1.85rem);margin:1.35em 0 .55em}
h3{font-size:1.08rem;letter-spacing:-.016em;margin:0 0 .4em}
p{max-width:85ch;margin:.55em 0 1em}a{color:#006954}footer{border-top:1px solid #cfdfd8;padding-top:1.1rem;margin-top:2.4rem}
.note,footer,.controls,label,summary{font-size:.92rem;color:#456063}
label,summary{font-weight:650}label{display:grid;gap:.3em;max-width:100%;width:fit-content}
select{min-width:0;max-width:100%;padding:.55rem;background:white;border:1px solid #90afa4;border-radius:.42rem;font:inherit;color:#163c40}
:focus-visible{outline:3px solid #ac5e23;outline-offset:3px}
.panel{overflow:auto;background:white;border-radius:.74rem;margin:.75rem 0}
table{border-collapse:collapse;white-space:nowrap;font-size:.91rem;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:.64em .72em;text-align:right;border-bottom:1px solid #deebe6}
th:first-child{text-align:left;position:sticky;left:0;background:white}
thead th,thead th:first-child{background:#dfede7}
tr.base>*{background:#ffefce}
tr.focal>*{background:#d8f3e9}
td.strong{font-weight:750}
summary{color:#006954;cursor:pointer;padding:.4rem 0}
.controls,.legend{display:flex;flex-wrap:wrap;gap:.8rem 1.25rem;align-items:center}
.legend{font-weight:680;margin:.75rem 0;font-size:.9rem}
.selected{color:#007361}.fixed{color:#a4451b}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.86rem;margin:1rem 0}
article{background:white;border-radius:.8rem;padding:1rem}
#cards article{background:#133f45;color:white}
#cards strong{color:#adf4d6;font-size:1.9rem;line-height:1.2;display:inline-block}
#cards p{font-size:.93rem;color:#d5e9e3;margin:.5rem 0 0}
svg{display:block;width:100%;margin:auto;color:#385963;font:13px system-ui,sans-serif;max-width:480px}
#curves{grid-template-columns:repeat(2,minmax(0,1fr))}
details{margin:.6rem 0}
@media(max-width:900px){
 main{padding:1.8rem 4vw 3rem}
 .grid,#curves{grid-template-columns:1fr}
 .grid article{padding:.86rem}
 #cards strong{font-size:1.55rem}
}
@media(max-width:540px){
 td,th{padding:.54em;font-size:.86rem}th:first-child{white-space:normal;min-width:88px}
 label{flex:1 1 13em}
}
</style>
<main>
<div class="tag">F621 &nbsp; / &nbsp; Associative memory</div>
<h1>Can a summary keep its place in the search?</h1>
<p>Compare three changes to a tree that searches passages by similarity. Each card counts the questions
where the search found <b>every required session</b> in four results on LongMemEval S.</p>
<div class="controls">
<label>Reference for paired changes<select id="base"><option value="A">A · Mean</option>
<option value="C">C · Original Transformer</option></select></label>
<label>Highlight a method<select id="arm"><option value="H">H · Hybrid</option>
<option value="L">L · Alignment</option><option value="M">M · Mixed depth</option></select></label>
</div>
<div id="cards" class="grid" aria-live="polite"></div>
<p id="goal"></p>
<p class="note">The target requires at least 390 complete retrievals, fewer than 133,692 vector
comparisons across all 500 requests, and more than A’s 7,703 correct retrievals on held-out
articles. C reached 7,743 on the same articles. The learned models trained on the first
two merges. The third tests a new depth.</p>
<h2>Finding every supporting session</h2>
<div class="panel" id="headline"></div>
<p class="note">All 470 questions with supporting sessions count, including 14 requiring more than four.
The other 30 count toward work. Any means at least one supporting session. A and C are the frozen
references from <a href="../../exp_00619/001_routing/index.html">F619</a>.</p>
<label>Compare gains and losses on<select id="task"><option value="memory">LongMemEval S · sessions</option>
<option value="articles">Held-out SQuAD · answer window</option></select></label>
<div class="panel" id="pairs"></div>
<p class="note" id="paired" aria-live="polite"></p>
<details><summary>Show surviving passages and cached search costs</summary>
<p>After each selection, count how often every needed session still has a passage. The second set
of columns requires the highest scoring passage from each of those sessions.</p>
<div id="survival" class="panel"></div>
<p class="note">The search opens 32 groups of eight windows, 16 groups of four, then eight pairs.
The top scan grows linearly with history length.</p>
<div id="cost" class="panel"></div>
<p class="note">Milliseconds on CPU using cached E5 vectors. Build includes preparation, ordering and
summary construction. H constructs both the fixed top and learned lower levels. Bytes count the
average amount of returned text. Compare vector counts and timings separately.</p>
</details>

<h2>Which level changed the ranking?</h2>
<p>Follow the highlighted method and reference through the three merges. Each plot shows a full
level in isolation. The first plot gives each method room for 16 original windows on each of
8,439 held-out SQuAD questions. The others use LongMemEval histories.</p>
<div class="legend" id="legend"></div>
<div class="grid" id="levels"></div>
<p class="note">At the third merge, the search first decides which branches to open. The hybrid
uses A for this decision and C for the two decisions below. In the actual search the budget
narrows from 256 windows to 64, then 16 and finally four.</p>
<div id="route" class="panel"></div>
<p class="note">The first four columns count questions where the annotated window survived
each selection. E5 best counts matches between the first returned window and the strongest
original E5 match in the full archive. This search costs 240 comparisons per question on held-out
articles from the SQuAD training file.</p>
<h2>Can a raw passage compete fairly?</h2>
<p>In 64 histories a single unmerged window passed through every level. The table counts
how often it beat every other vector at each merge, and how often the search reached it.
One of these 64 windows ranked in the top 16 among all original windows. A different one
belonged to a required session.</p>
<div class="panel" id="tails"></div>
<p class="note">Top 16 and Support count those two windows among third-merge wins. Reached counts
raw windows that made the final shortlist. Support reached tracks the one from a required session.
The margin is the median difference between the raw score and the strongest summary score
at the third merge. A positive difference favors the raw window.</p>
<p id="calibration"></p>
<details><summary>Compare complete and partial groups</summary>
<p>Columns group histories by the number of windows left after forming groups of eight.
Each fraction counts complete retrievals among supported questions in that group.</p>
<div class="panel" id="incomplete"></div>
</details>
<details><summary>Inspect depth, spread and score shifts</summary>
<p>On complete groups, compare each method with averaging at the same merge. Higher correlation
means the scores move together. A common shift can change which raw passage wins against a
summary while preserving the order among summaries.</p>
<label>Measure<select id="stat"></select></label>
<div class="panel" id="geometry"></div>
<p class="note">Spread and participation rank use matched sample counts after centering each
history. Participation rank measures how many directions carry the variation.
<a href="../../exp_00620/001_geometry/index.html">See how F620 measured the original drift</a>.</p>
</details>

<h2>How did the two new models learn?</h2>
<p>Both saw the same training examples over 4,096 updates. We selected each checkpoint using
the lowest original development loss after training began. Lower is better. The highlighted
point on each curve marks the selected step.</p>
<label>Show development curves<select id="curve"><option value="mean">Original ranking loss</option>
<option value="aux">Additional objective</option></select></label>
<div class="grid" id="curves"></div>
<p id="fit" class="note"></p>
<div class="panel" id="weights"></div>
<details><summary>Compare every open panel</summary>
<label>Benchmark<select id="panel"></select></label>
<div class="panel" id="bench"></div>
<p class="note">First checks the top result. All and Any look at the first four. Only the copy
panel uses a reader. Its Copy count requires both an exact answer and all supporting records.</p>
</details>
<footer>One seed · 619. Frozen embeddings. The public questions have been reused across experiments.
A positive result still needs confirmation on fresh inputs.</footer>
<noscript>Enable JavaScript to inspect the offline results.</noscript>
</main>
<script>
const data=PAYLOAD, {memory,articles,geometry,training,panels}=data
const $=id=>document.getElementById(id)
const names={A:'A · Mean',C:'C · Transformer',H:'H · Hybrid',L:'L · Alignment',M:'M · Mixed depth'}
const arms=Object.keys(names), candidates=['H','L','M']
const descriptions={
 H:'Average at the top and reuse C at the two lower levels.',
 L:'Train both levels to match the center and spread of the original vectors.',
 M:'Train the search to compare raw windows, pairs and groups of four together.'
}
const metrics={energy:'Spread',rank:'Participation rank',offset:'Mean offset from A',
 corr:'Score correlation with A',winner:'Winner agreement with A',score:'Mean query score',
 median_margin:'Median margin of the unmerged window'}
const count=x=>x.toLocaleString('en-US')
const fixed=(x,d=3)=>x==null?'—':x.toFixed(d)
const signed=(v,d=0)=>(v>0?'+':'')+fixed(v,d)
const pct=x=>x==null?'—':fixed(100*x,2)+'%'
const rows=(list,fn)=>list.map(fn).join('')
function table(id,label,cols,row,methods=arms){
 $(id).innerHTML='<table aria-label="'+label+'"><thead><tr>'+rows(['Method',...cols],
  c=>'<th scope="col">'+c+'</th>')+'</tr></thead><tbody>'+rows(methods,a=>{
   const cl=a===$('arm').value?'focal':a===$('base').value?'base':''
   return '<tr class="'+cl+'"><th scope="row">'+names[a]+'</th>'+rows(row(a),
    (cell,i)=>'<td'+(i===0?' class="strong"':'')+'>'+cell+'</td>')+'</tr>'
  })+'</tbody></table>'
}
function compare(){
 const b=$('base').value
 $('cards').innerHTML=rows(candidates,a=>'<article><h3>'+names[a]+'</h3><strong>'+memory[a].all+
  '</strong> / 470 &nbsp; '+signed(memory[a].all-memory[b].all)+' vs '+b+'<p>'+descriptions[a]+'</p></article>')
 const met=candidates.filter(a=>memory[a].all>=390&&memory[a].reads<133692&&articles[a].complete>articles.A.complete)
 $('goal').textContent=met.length?'Methods meeting all three retrieval targets — '+met.map(a=>names[a]).join(', ')+'.':
  'None of the three changes met all three retrieval targets.'
 table('headline','All and any supporting sessions at four',
  ['All /470','One /170','Several /300','Any /470','Comparisons'],a=>{
   const r=memory[a]
   return [r.all,r.single,r.multi,r.any,count(r.reads)]
  })
 const primary=$('task').value==='memory', task=primary?memory:articles, field=primary?'all':'complete'
 table('pairs','Changes against '+names[b],['All /'+(primary?'470':'8,439'),'Gained','Lost','Net','95% interval'],a=>{
  const result=task[a], v=result.vs[b]
  if(a===b)return [count(result[field]),'—','—','—','—']
  const interval=(primary?v.net_ci95:v.ci95_pp).map(n=>signed(n,primary?0:2)).join(' to ')
  return [count(result[field]),v.gained,v.lost,signed(v.gained-v.lost),interval]
 })
 $('paired').textContent='Gains and losses count questions that changed outcome against '+names[b]+
  '. The paired 95% interval estimates the net change in '+(primary?'questions.':
  'percentage points, resampling the 44 articles together with their questions.')
 table('survival','Survival of every session and of its highest scoring passage',
  ['Top','Middle','Last','Best at top','Best at middle','Best at last'],a=>{
   const v=memory[a].survival
   return [v.top,v.middle,v.visited,v.full_top,v.full_middle,v.full_visited]
  })
 table('cost','Average preparation and construction time, lookup latency and returned bytes',
  ['Prepare','Order','Summarize','Build','Lookup p50','Lookup p95','Bytes'],a=>{
   const v=memory[a]
   return [v.mean_prepare_ms,v.mean_order_ms,v.mean_build_ms,v.mean_total_build_ms,v.p50_ms,v.p95_ms]
    .map(x=>fixed(x,2)).concat(count(Math.round(v.mean_returned_bytes)))
  })
 table('route','Held-out article retrieval after each selection',
  ['256 left','64 left','16 left','Final four','E5 best'],a=>{
   const v=articles[a]
   return [...v.route,v.complete,v.peak].map(count)
  })
 table('tails','Raw window wins in 64 histories by merge and final margin',
  ['First','Second','Third','Top 16','Support','Reached','Support reached','Margin'],a=>{
   const s=memory[a].singleton, levels=geometry[a], top=levels[2]
   return [...levels.map(z=>z.singletons),top.win_top16,top.win_support,s.visited,s.reached_support,signed(s.median_margin,3)]
  })
 const top=a=>geometry[a][2], irrelevant=a=>top(a).singletons-top(a).win_support
 const improved=candidates.filter(a=>irrelevant(a)<irrelevant('C')&&Math.abs(top(a).offset)<Math.abs(top('C').offset))
 $('calibration').textContent='The calibration target requires fewer irrelevant wins and a smaller absolute mean score shift than C at the third merge. '+
  (improved.length?'Methods meeting both conditions — '+improved.join(', ')+'.':'No method met both conditions.')
 table('incomplete','Required sessions found by number of windows left over',
  memory.A.tails.map((s,i)=>i+' left'),a=>memory[a].tails.map(s=>s.candidate+'/'+s.n))
}
function geometryTable(){
 const key=$('stat').value, format=v=>key==='winner'?pct(v):fixed(v,key==='rank'?1:4)
 table('geometry',metrics[key],['First merge','Second merge','Third merge'],
  a=>geometry[a].map(z=>format(z[key])))
}
function benchmark(){
 const p=panels[$('panel').value], copy='em_all' in p.arms.A
 table('bench',p.label,['All /'+count(p.n),'Any','First','Comparisons',...copy?['Copy']:[]],a=>{
  const r=p.arms[a]
  return [r.all,r.any,r.first,r.reads,...copy?[r.em_all]:[]].map(count)
 })
}
function axes(label,min,max,xLabels,fmt,shade){
 const y=v=>20+128*(max-v)/(max-min)
 const svg='<svg viewBox="0 0 352 188" role="img" aria-label="'+label+'">'+
  (shade?'<rect fill="#fff2da" x="253" y="6" width="95" height="177" rx="7"/>':'')+
  rows([0,1,2,3,4],i=>{
   const v=min+(max-min)*i/4
   return '<path stroke="#d3e3dc" d="M58 '+y(v)+'H339"/><text fill="currentColor" x="53" y="'+
     (y(v)+4)+'" text-anchor="end">'+fmt(v)+'</text>'
  })+rows(xLabels,([x,label])=>'<text text-anchor="middle" fill="currentColor" x="'+x+'" y="174">'+label+'</text>')
 return [svg,y]
}
function line(points,ref){
 return '<polyline fill="none" stroke="'+(ref?'#a4451b':'#007361')+'" stroke-width="2.6" '+
  (ref?'stroke-dasharray="6 4" ':'')+'points="'+points.join(' ')+'"/>'
}
function marker(x,y,label,ref){
 return '<g transform="translate('+x+' '+y+')"><title>'+label+'</title>'+
  (ref?'<rect x="-5.3" y="-5.3" width="10.6" height="10.6" fill="white" stroke="#a4451b" stroke-width="2.4"/>':
  '<circle r="4.6" fill="#007361" stroke="white"/>')+'</g>'
}
function levelCharts(){
 const m=$('arm').value,b=$('base').value
 $('legend').innerHTML='<span class="selected">● '+names[m]+' · solid</span><span class="fixed">□ '+
   names[b]+' · dashed</span><span>Shaded · untrained third merge</span>'
 const labels=['First','Second','Third'], x=i=>88+106*i
 const charts=[
  ['SQuAD window retained',a=>articles[a].direct16,count,v=>count(Math.round(v)),8500],
  ['Mean query score',a=>geometry[a].map(z=>z.score),v=>fixed(v),v=>fixed(v,2),1],
  ['Winner agreement with A',a=>geometry[a].map(z=>z.winner),pct,v=>Math.round(100*v)+'%',1]
 ]
 $('levels').innerHTML=rows(charts,([title,get,fmt,axis,limit])=>{
  const low=Math.min(...get(m),...get(b),0)
  const desc=a=>a+' · '+get(a).map(fmt).join(', ')
  let [svg,y]=axes(title+'. '+desc(m)+'. '+desc(b),low<0?Math.floor(low*10)/10:0,limit,
   labels.map((v,i)=>[x(i),v]),axis,true)
  for(const a of [b,m]){
   const vals=get(a)
   svg+=line(vals.map((v,i)=>x(i)+','+y(v)),a===b)
   svg+=rows(vals,(v,i)=>marker(x(i),y(v),labels[i]+' · '+a+' · '+fmt(v),a===b))
  }
  return '<article><h3>'+title+'</h3>'+svg+'</svg><div class="selected">'+desc(m)+
   '</div><div class="fixed">'+desc(b)+'</div></article>'
 })
}
function learning(){
 const k=$('curve').value, common=k==='mean', fits=['L','M']
 $('curves').innerHTML=rows(fits,a=>{
  const fit=training[a], values=(common?fits:[a]).flatMap(b=>training[b].curve.map(p=>p[k]))
  const min=Math.min(...values), max=Math.max(...values), span=Math.max(.0001,max-min)
  const x=i=>64+i*252/4096, chosen=fit.curve.find(p=>p.step===fit.step)
  const title=names[a]+(common?'':' · '+(a==='L'?'moment penalty':'mixed loss'))
  let [svg,y]=axes(title+'. Step '+fit.step+' · '+fixed(chosen[k],4),min-span*.08,max+span*.08,
   [0,1024,2048,3072,4096].map(i=>[x(i),count(i)]),v=>fixed(v,span<.1?3:2),false)
  svg+=line(fit.curve.map(p=>x(p.step)+','+y(p[k])),false)
  svg+=rows(fit.curve,p=>'<circle cx="'+x(p.step)+'" cy="'+y(p[k])+'" r="2.1" fill="#007361"><title>'+
   count(p.step)+' updates · '+fixed(p[k],5)+'</title></circle>')
  svg+=marker(x(chosen.step),y(chosen[k]),count(chosen.step)+' updates · '+fixed(chosen[k],5),false)
  return '<article><h3>'+title+'</h3>'+svg+'</svg><div class="selected">'+fixed(chosen[k],4)+
   ' at '+count(chosen.step)+' updates</div></article>'
 })
 $('fit').textContent=common?'Both plots use the same scale for the original ranking loss.':
  'The scales differ. L measures drift in the mean and standard deviation. M measures ranking loss on a mixture of depths. Both use fixed development examples.'
 table('weights','Selected checkpoints on the original ranking loss',
  ['Initial','Best','Step','Parameters','Seconds'],a=>{
   const f=training[a]
   return [fixed(f.initial,4),fixed(f.best,4),count(f.step),count(f.parameters),fixed(f.seconds,1)]
  },fits)
}
for(const [key,label] of Object.entries(metrics))$('stat').add(new Option(label,key))
panels.forEach((p,i)=>$('panel').add(new Option(p.label,i)))
function update(){compare();levelCharts();geometryTable();learning();benchmark()}
for(const k of ['arm','base'])$(k).onchange=update
$('task').onchange=compare
$('curve').onchange=learning
$('panel').onchange=benchmark
$('stat').onchange=geometryTable
update()
</script></html>"""


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python page.py OUT")
    out = Path(sys.argv[1])
    data = json.dumps(payload(out), allow_nan=False, separators=(",", ":"))
    (out/"index.html").write_text(HTML.replace("PAYLOAD",data),encoding="utf-8")
