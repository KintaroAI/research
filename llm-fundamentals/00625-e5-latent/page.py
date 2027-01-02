"""F625. Offline report from verified summaries and development histories."""
import json
import math
from pathlib import Path
import runpy
import sys


ARMS = ("A", "C", "H", "L", "J", "S", "R")
REQUIRED = ("A", "C", "R", "S")
TRAIN = ("J", "S", "R")
TITLES = runpy.run_path(str(Path(__file__).resolve().parents[1]/"00615-e5-short/page.py"))["TITLES"]


def check(condition, label):
    if not condition:
        raise ValueError(label)


def fields(entry, keys):
    return {key:entry[key] for key in keys.split()}


def stages(item):
    return [*item["direct16"], *item["route"], item["complete"]]


def transfer(data):
    articles = data["by_article"]
    models = data["arms"]
    gate = data["decision"]
    check((data["questions"], data["articles"], data["flat_all"], data["comparisons"]) ==
          (8439, 44, 8154, 240) and len(articles) == len({r["article"] for r in articles}) == 44
          and sum(r["questions"] for r in articles) == 8439
          and sum(r["flat_all"] for r in articles) == 8154, "article coverage")
    check((gate["metric"], gate["merge"], gate["candidate"], tuple(gate["required"])) ==
          ("direct16", 3, "J", REQUIRED) and data["bootstrap"]["draws"] == 20000,
          "unexpected primary decision")
    result = dict(articles=articles, arms={}, pairs={}, passed=gate["passed"])
    for a in ARMS:
        row = models[a]
        totals = [sum(v) for v in zip(*(stages(r["arms"][a]) for r in articles), strict=True)]
        check(totals == stages(row) and len(totals) == 7 and totals[3:] == sorted(totals[3:], reverse=True),
              (a, "article totals or route"))
        flat = row["vs_flat"]
        check(flat["kept"] == row["retained_flat"] and flat["kept"]+flat["lost"] == data["flat_all"]
              and flat["kept"]+flat["gained"] == row["complete"], (a, "flat comparison"))
        result["arms"][a] = dict(**fields(row, "direct16 route complete"), flat=fields(flat, "kept gained lost"))
        if a == "J":
            continue
        pair = models["J"]["vs_"+a]
        comparisons = [*pair["direct16"], *pair["route"], pair]
        result["pairs"][a] = []
        for new, old, item in zip(stages(models["J"]), totals, comparisons, strict=True):
            low, high = item["ci95_pp"]
            check(low <= high and new-old == item["net"] == item["gained"]-item["lost"] and
                  math.isclose(item["change_pp"], 100*(new-old)/8439, abs_tol=1e-10), (a,"paired change"))
            result["pairs"][a].append(fields(item, "gained lost net change_pp ci95_pp"))
    passed = {a: result["pairs"][a][2]["ci95_pp"][0] > 0 for a in REQUIRED}
    check(passed == gate["passed_by_control"] and all(passed.values()) == gate["passed"] and
          models["L"]["direct16"][2] == 4973, "transfer decision")
    return result


def diagnostic(data, articles):
    labels = {str(r["article"]) for r in articles}
    check((data["contexts"], data["articles"], data["archives"], data["paths"]) == (1693,44,3,384),
          "diagnostic coverage")
    scores, geometry = {}, {"raw":[data["raw"]]}
    for a in ARMS:
        row = data["arms"][a]
        geometry[a] = row["geometry"]
        check([g["depth"] for g in geometry[a]] == [1,2,3], (a,"merge depths"))
        scores[a] = {}
        for name in (("direct","head") if a in TRAIN else ("direct",)):
            s = row[name]
            by = s["by_article"]
            check(set(by) == labels and sum(r["n"] for r in by.values()) == s["n"] == 1693 and
                  sum(r["wins"] for r in by.values()) == s["wins"], (a,name,"contexts"))
            for r in [s,*by.values()]:
                check(0 <= r["wins"] <= r["wins"]+r["ties"] <= r["n"]
                      and math.isclose(r["gap"], r["true"]-r["displaced"], abs_tol=1e-10)
                      and r["ordered"] <= r["unordered"]+1e-10, (a,name,"context scores"))
            scores[a][name] = s
    for method, stages_ in geometry.items():
        for g in stages_:
            check(1-1e-5 < g["norm_min"] <= g["norm_max"] < 1+1e-5 and g["spread"] >= 0,
                  (method, "invalid summary norm or spread"))
    return scores, geometry


def training(out, info):
    check(info["steps"] == 4096 and info["seed"] == 619 and info["aux_seed"] == 625,
          "training run")
    curves = {}
    for a in TRAIN:
        log = json.loads((out/(a+"_curve.json")).read_text())
        row = info["arms"][a]
        check([p["step"] for p in log] == [0,16,64,128,*range(256,4097,256)], (a,"evaluation times"))
        best = min(log[1:], key=lambda p:p["mean"])
        check((best["step"],best["mean"]) == (row["step"],row["best"]), (a,"selected checkpoint"))
        curves[a] = fields(row, "step best seconds parameters head_parameters peak_bytes")
        curves[a]["points"] = [fields(p,"step mean aux") for p in log]
    return curves


def evidence(data):
    group = data["primary"]
    check((data["k"], group["n"], group["queries"], group["over_budget"]) == (4,470,500,14),
          "LongMemEval coverage")
    memory = {}
    for a in ARMS:
        item = group["arms"][a]
        check(item["all"] == item["single"]+item["multi"] <= item["any"] <= 470
              and item["singleton"]["n"] == 64, (a, "LongMemEval counts"))
        memory[a] = fields(item, "all any single multi reads p50_ms p95_ms mean_returned_bytes")
        memory[a]["tail"] = fields(item["singleton"], "won median_margin visited")
    panels = []
    for suite, tests in data["panels"].items():
        for t in tests:
            label = TITLES[t["dataset"]]
            if t["scale"] != "mixed":
                label += f' · {t["scale"]:,} records'
            if suite == "copy":
                label += " · copy reader"
            keys = "all any first reads"+(" em em_all" if suite == "copy" else "")
            values = {a:fields(t["arms"][a], keys) for a in ARMS}
            if suite == "fixed":
                for a in ARMS:
                    damage = data["damage"][a][str(t["scale"])]
                    check(damage["intact"] == values[a]["all"], (a,"damaged cue control"))
                    values[a]["rotated"] = damage["damaged"]
            panels.append(dict(label=label, n=t["n"], arms=values))
    check(len(panels) == len({p["label"] for p in panels}) == 25, "open panels")
    panels.sort(key=lambda p:not p["label"].startswith("LongMemEval"))
    return memory, panels


def payload(out):
    def load(name):
        return json.loads((out/(name+".json")).read_text())
    data = transfer(load("transfer"))
    scores, geometry = diagnostic(load("latent"), data["articles"])
    memory, panels = evidence(load("open"))
    return dict(**data, scores=scores, geometry=geometry, memory=memory, panels=panels,
                curves=training(out, load("training")))


HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>F625 · Predicting the missing paragraph</title>
<style>
*{box-sizing:border-box}
body{margin:0;color:#172e40;background:#f6f5ef;font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1100px,92%);margin:auto;padding:2.3rem 0 3rem}
h1,h2,h3{letter-spacing:-.034em;line-height:1.15}
h1{font-size:clamp(2rem,4.25vw,3.25rem);margin:.34em 0}
h2{font-size:clamp(1.4rem,3.5vw,1.85rem);margin:1.38em 0 .45em}
h3{font-size:1.04rem;margin:0 0 .45rem;letter-spacing:-.01em}
p{max-width:94ch;margin:.55em 0 .9em}
.tag{letter-spacing:.14em;font-size:.76rem;text-transform:uppercase;color:#06685c;font-weight:750}
.note,footer,small{color:#495f6c;font-size:.91rem}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.85rem;margin:1rem 0}
article,.panel{background:white;border:1px solid #dce3e0;border-radius:.72rem}
article{padding:1rem;overflow-wrap:anywhere}
#overview article:first-child{background:#143f45;color:white}
article strong{font-size:2rem;line-height:1.12}
small{display:block;margin-top:.48em}
#overview article:first-child small{color:#cceddf}
#verdict{font-weight:690}
.panel{overflow:auto;margin:.75rem 0}
table{border-collapse:collapse;white-space:nowrap;text-align:right;width:100%;font-size:.92rem}
td,th{padding:.59em .8em;border-bottom:1px solid #e1e8e5}
th:first-child{text-align:left;position:sticky;left:0;z-index:1;background:white}
thead th,thead th:first-child{background:#e4edeb}
tbody tr:last-child>*{border:0}
tr.J>*,tr.J th:first-child{background:#d9f0e6;color:#004d41}
tr.S th{color:#8e3e18}tr.R th{color:#4e5393}
.controls{display:flex;align-items:end;gap:.75rem;flex-wrap:wrap;margin:.75rem 0}
label,summary{font-weight:665;font-size:.92rem}
label{display:grid;gap:.3rem;min-width:0;max-width:100%}
select,button{color:inherit;font:inherit;cursor:pointer;background:white;border:1px solid #a6b9bb;
 border-radius:.45rem;max-width:100%;min-width:0;padding:.52rem .68rem}
button:hover:enabled{border-color:#046a5e}
:focus-visible{outline:3px solid #b44b1b;outline-offset:3px}
details{border-top:1px solid #cfdbd6;margin-top:1rem}
summary,a{cursor:pointer;color:#006355}
summary{padding:.68rem 0}
#pairs th:last-child,#pairs td:last-child{text-align:center}
.interval{position:relative;display:block;height:1.3rem;min-width:155px}
.interval i{position:absolute;top:46%;height:3px;background:var(--ink);border-radius:2px}
.interval b{position:absolute;top:50%;transform:translate(-50%,-50%);height:.65rem;width:.65rem;
 border:1px solid white;background:var(--ink);border-radius:50%}
.interval:before{content:"";height:140%;position:absolute;left:50%;top:-15%;border-left:1px dashed #819a9f}
#plot svg{display:block;width:100%;overflow:visible}
#plot text{font:12px system-ui,sans-serif;fill:#435e6f}
.legend{display:flex;gap:1rem;flex-wrap:wrap;font-weight:680;font-size:.92rem}
.legend b{padding-left:.45rem;border-left:4px solid}
#curves{padding:1rem}
footer{padding-top:1rem;margin-top:2rem;border-top:1px solid #cedbd7}
@media(max-width:690px){
 main{padding-top:1.35rem}
 .grid{grid-template-columns:1fr;gap:.6rem}
 .controls label{flex:1 1 14rem}
 article,#curves{padding:.76rem}
 article strong{font-size:1.7rem}
 th,td{font-size:.86rem;padding:.52em}
 th:first-child{white-space:normal;min-width:84px}
}
</style>
<main>
<div class="tag">F625 &nbsp; / &nbsp; Associative memory</div>
<h1>Can predicting a paragraph improve search?</h1>
<p>A shared model learns to merge pairs of passages, then pairs of pairs.
The new model, <b>J</b>, also predicts a missing paragraph’s embedding.
Can it pick useful groups of eight, one merge beyond training?</p>
<div id="overview" class="grid"></div>
<p id="verdict"></p>
<p class="note">The primary test gives each method room for just 16 original windows.
J must beat A, C, R and S at merge three, with each paired 95% interval entirely above zero.
These comparisons use 8,439 questions from 44 held-out SQuAD articles and one training seed.</p>

<h2>J against each alternative</h2>
<p>J predicts the center from two paragraphs before it and two after it.
S uses the same inputs but predicts a different paragraph from the same article.
R reconstructs the four visible embeddings. All three also train for retrieval.</p>
<div class="controls">
<label>Compare on<select id="stage">
<option>Independent merge 1 · pairs</option>
<option>Independent merge 2 · groups of four</option>
<option selected>Independent merge 3 · primary test</option>
<option>Search after groups of eight</option>
<option>Search after groups of four</option>
<option>Search after pairs</option>
<option>Search in the final four</option>
</select></label>
</div>
<div id="pairs" class="panel"></div>
<p class="note" id="intervalNote"></p>
<p class="note">Each row subtracts the other method from J. Gains and losses count questions.
Intervals in percentage points use 20,000 paired resamples of articles. An interval crossing zero
leaves the direction uncertain. The intervals omit seed variation and multiple-comparison adjustments.</p>
<details><summary>How the four earlier methods work</summary>
<p>A normalizes the sum of two children. C learns a correction to that sum with retrieval alone.
H uses C’s pairs and groups of four but computes groups of eight from A’s averages.
L adds a penalty for shifting the mean and spread of the original embeddings.
H and L are descriptive comparisons outside the primary decision.</p></details>

<h2>A single merge and a complete search</h2>
<p>Each independent test scores every group at one depth. It retains eight pairs, four groups of four,
or two groups of eight. The actual search starts with 32 groups of eight, keeps 16 groups of four
and eight pairs, then ranks up to 16 original windows. Each search costs 240 comparisons.</p>
<div class="controls">
<label>Compare all methods on<select id="article"></select></label>
<label>Display<select id="unit"><option>Questions</option><option>Percent of questions</option></select></label>
</div>
<p id="articleNote" aria-live="polite"></p>
<div id="depth" class="panel"></div>
<p class="note">The three independent columns each allow 16 windows. The four search columns follow
one path, so a question counted in a later column survived every earlier choice.
Each question has one designated answer window in an archive of 1,024 windows.</p>
<details><summary>Which full-scan successes survived the search?</summary>
<div id="flat" class="panel"></div>
<p class="note">Across all articles the full scan returned the target on 8,154 questions.
A new success means the tree found a target that the full scan ranked below fourth.</p></details>

<h2>Did the predictions identify the hidden paragraph?</h2>
<p>The test compares two targets from the same article using 1,693 held-out contexts in document order.
It compares the average cosine across four output slots for the true center and a displaced center.
A win requires a strictly higher score for the true one.</p>
<div class="controls">
<label>Read from<select id="view">
<option>Auxiliary predictor · three fits</option>
<option>Quartet summary alone · all methods</option>
</select></label>
<label>Contexts<select id="document"></select></label>
</div>
<div id="masked" class="panel"></div>
<p class="note">The auxiliary predictor runs only during training and this diagnostic.
For the summary alone each slot repeats the centered group vector.
Reconstruction compares predictions with the visible inputs in order, then with the best one-to-one assignment.</p>

<h2>Did the summaries stay distinct?</h2>
<p>We centered vectors within each of the three retrieval archives and pooled 384 matched paths.
Spread is the average squared distance from the archive mean. Participation rank estimates how many
directions carry the variation. Neither measure alone establishes retrieval quality.</p>
<div class="controls">
<label>Measure<select id="measure"><option value="rank">Participation rank</option>
<option value="spread">Spread</option><option value="entropy">Entropy rank</option>
<option value="leading">Variance in the first direction</option></select></label>
<label>Matched paths<select id="sample"><option>First sample</option><option>Second sample</option></select></label>
</div>
<div id="geometry" class="panel"></div>
<p class="note">Both samples follow the same groups of eight, so their last column agrees.
A dash marks a direction measure that cannot be computed when spread vanishes.
The original and merged vectors passed a unit norm check within 0.00001.</p>

<h2>Training and checkpoint selection</h2>
<p>Every fit uses the same batches of 128 retrieval questions and 128 paragraph contexts.
The selected checkpoint minimizes development retrieval loss. The auxiliary tasks have different targets,
so their loss values describe separate tasks.</p>
<article id="curves">
<div class="legend" id="legend"></div>
<div class="controls">
<label>Development loss<select id="loss"><option value="mean">Retrieval</option>
<option value="aux">Auxiliary cosine distance</option></select></label>
<label>Inspect update<select id="step"></select></label>
</div>
<div id="plot"></div>
<small id="snapshot" aria-live="polite"></small>
</article>
<div id="training" class="panel"></div>
<p class="note" id="params"></p>

<h2>Does the method retrieve conversation evidence?</h2>
<p>LongMemEval S counts all required sessions in the first four. Of 500 requests, 470 have labeled evidence,
including 14 that require more than four. All requests count toward work.</p>
<div id="memory" class="panel"></div>
<p id="conversation"></p>
<details><summary>Unmerged windows, cached times and returned bytes</summary>
<div id="tails" class="panel"></div>
<p class="note">In 64 histories one original window competes with groups of eight. Wins count cases
where that window outranks every merged vector. The margin subtracts the best merged score.
Lookup times exclude encoding and diagnostic work.</p></details>
<details><summary>Compare all 25 open tests</summary>
<div class="controls"><label>Test and archive size<select id="panel"></select></label></div>
<div id="extras" class="panel"></div>
<p class="note">All needs every required record. Any and First count a hit anywhere or at rank one.
Only the copy reader checks exact answers. Copy + all also requires all evidence.
Rotated counts retrievals with mismatched questions on the fixed NoLiMa histories.</p></details>
<footer>One shared retrieval schedule · Frozen E5-base-v2 windows ·
<a href="../../exp_00621/001_repairs/index.html">Earlier alignment study F621</a></footer>
</main>
<script>
const {articles,arms,pairs,passed,scores,geometry,memory,curves,panels}=PAYLOAD
const names={A:'A · Mean',C:'C · Retrieval',H:'H · Hybrid',L:'L · Alignment',J:'J · Hidden',S:'S · Displaced',R:'R · Reconstruct'}
const methods=['A','C','H','L','J','S','R'], trained=['J','S','R'], required=['A','C','R','S']
const colors={J:'#00695c',S:'#a54517',R:'#595899'}
const $=id=>document.getElementById(id)
const num=x=>x.toLocaleString('en-US')
const pct=x=>(x*100).toFixed(1)+'%'
const signed=(x,d=0)=>(x>0?'+':'')+x.toFixed(d)
const html=(items,fn)=>items.map(fn).join('')
function table(id,caption,headers,rows){
 $(id).innerHTML='<table aria-label="'+caption+'"><thead><tr>'+html(headers,h=>'<th scope="col">'+h+'</th>')+
  '</tr></thead><tbody>'+html(rows,([a,...cells])=>'<tr class="'+a+'"><th scope="row">'+names[a]+
   '</th>'+html(cells,v=>'<td>'+v+'</td>')+'</tr>')+'</tbody></table>'
}
function summary(){
 const failed=required.filter(a=>pairs[a][2].ci95_pp[0]<=0)
 $('overview').innerHTML=html([
   ['Independent merge 3',arms.J.direct16[2],8439,(4-failed.length)+' of 4 required comparisons passed'],
   ['Actual search · final four',arms.J.complete,8439,signed(arms.J.complete-arms.A.complete)+' questions vs averaging'],
   ['All conversation evidence',memory.J.all,470,signed(memory.J.all-memory.A.all)+' questions vs averaging']
 ],([label,value,n,note])=>'<article><h3>J · '+label+'</h3><strong>'+num(value)+'</strong> / '+num(n)+'<small>'+note+'</small></article>')
 $('verdict').textContent=passed?'J cleared the primary test against all four controls.':
   'J missed the primary target. The lower bound was at or below zero against '+
   new Intl.ListFormat('en').format(failed)+'.'
 table('flat','Flat evidence retained at four',['Method','Kept /8,154','Lost','New','Final four'],
   methods.map(a=>[a,...['kept','lost','gained'].map(k=>num(arms[a].flat[k])),num(arms[a].complete)]))
 table('memory','Complete retrieval on LongMemEval S',['Method','All /470','Single /170','Multiple /300','Any /470','Comparisons'],
   methods.map(a=>{const r=memory[a];return [a,r.all,r.single,r.multi,r.any,num(r.reads)]}))
 table('tails','Partial groups and cached cost',['Method','Wins /64','Median margin','Visited /64','p50 ms','p95 ms','Mean bytes returned'],
   methods.map(a=>{const r=memory[a];return [a,r.tail.won,signed(r.tail.median_margin,3),r.tail.visited,
     r.p50_ms.toFixed(3),r.p95_ms.toFixed(3),num(Math.round(r.mean_returned_bytes))]}))
 const qualifies=memory.J.all>=390&&memory.J.reads<133692&&arms.J.complete>arms.A.complete
 $('conversation').textContent='J '+(qualifies?'met':'missed')+' the conversation target of at least 390 complete returns below 133,692 comparisons with a final article gain over A. These open histories have been used before.'
 table('training','Training cost and selection',['Method','Best update','Retrieval loss','Fit seconds','Peak MiB'],
   trained.map(a=>{const c=curves[a];return [a,num(c.step),c.best.toFixed(5),c.seconds.toFixed(1),(c.peak_bytes/1048576).toFixed(1)]}))
 $('params').textContent='Each model has '+num(curves.J.parameters)+' merge parameters and '+num(curves.J.head_parameters)+
  ' parameters in the auxiliary predictor. The predictor adds no search cost. GPU memory shows peak allocation during fitting.'
}
function compare(){
 const i=$('stage').selectedIndex
 const refs=[...required,'L','H']
 const limit=1.12*Math.max(.01,...refs.flatMap(a=>[pairs[a][i].change_pp,...pairs[a][i].ci95_pp].map(Math.abs)))
 const x=v=>50+50*v/limit
 table('pairs','J minus each alternative',['Alternative','Gained','Lost','Net','Change in points','95% interval','← Lower · Higher →'],
  refs.map(a=>{
   const d=pairs[a][i], [lo,hi]=d.ci95_pp
   const color=lo>0?'#006c5e':hi<0?'#a94424':'#425f7c'
   const plot='<span aria-hidden="true" class="interval" style="--ink:'+color+'"><i style="left:'+x(lo)+'%;width:'+
     (x(hi)-x(lo))+'%"></i><b style="left:'+x(d.change_pp)+'%"></b></span>'
   return [a,num(d.gained),num(d.lost),signed(d.net),signed(d.change_pp,2),signed(lo,2)+' to '+signed(hi,2),plot]
  }))
 $('intervalNote').textContent=(i===2?'This is the primary comparison. ':'This comparison is descriptive. ')+
   'The vertical line marks zero. Each dot shows the estimated difference, with its 95% interval on a shared scale.'
}
function depth(){
 const entry=$('article').selectedIndex===0?{questions:8439,flat_all:8154,arms}:articles[$('article').selectedIndex-1]
 const display=v=>$('unit').selectedIndex===0?num(v):pct(v/entry.questions)
 $('articleNote').textContent='The full scan found '+num(entry.flat_all)+' of '+num(entry.questions)+' designated windows.'
 table('depth','Independent tests and successive search stages',
  ['Method','Merge 1','Merge 2','Merge 3','256 left','64 left','16 left','Final four'],
  methods.map(a=>{const r=entry.arms[a];return [a,...[...r.direct16,...r.route,r.complete].map(display)]}))
}
function masked(){
 const head=$('view').selectedIndex===0
 const article=$('document').value
 table('masked','Held-out target discrimination and reconstruction',
   ['Method','Wins / contexts','Win rate','Ties','True','Displaced','Gap','In order','Best match'],
   (head?trained:methods).map(a=>{
     const row=scores[a][head?'head':'direct']
     const r=article==='all'?row:row.by_article[article]
     return [a,num(r.wins)+' / '+num(r.n),pct(r.wins/r.n),r.ties,r.true.toFixed(3),r.displaced.toFixed(3),signed(r.gap,3),
       r.ordered.toFixed(3),r.unordered.toFixed(3)]
   }))
}
function dimensions(){
 const metric=$('measure').value
 function format(s){
   const v=($('sample').selectedIndex?s.second:s)[metric]
   return v===null?'—':metric==='leading'?pct(v):v.toFixed(metric==='spread'?4:1)
 }
 table('geometry','Geometry of matched paths',['Method','Originals','Merge 1','Merge 2','Merge 3'],
   methods.map(a=>[a,format(geometry.raw[0]),...geometry[a].map(format)]))
}
function tasks(){
 const panel=panels[$('panel').selectedIndex]
 const copy='em' in panel.arms.A, rotated='rotated' in panel.arms.A
 table('extras','Evidence and answer checks',['Method','All /'+num(panel.n),'Any','First','Comparisons',
   ...(copy?['Copy','Copy + all']:[]),...(rotated?['Rotated']:[])],
   methods.map(a=>{const r=panel.arms[a];return [a,num(r.all),num(r.any),num(r.first),num(r.reads),
     ...(copy?[r.em,r.em_all]:[]),...(rotated?[r.rotated]:[])]}))
}
function plot(){
 const host=$('plot'), metric=$('loss').value, active=$('step').selectedIndex
 const width=Math.max(234,host.clientWidth)
 const l=55,r=width-25,t=15,b=194
 const values=trained.flatMap(a=>curves[a].points.map(p=>p[metric]))
 const margin=Math.max(.0001,(Math.max(...values)-Math.min(...values))*.09)
 const lo=Math.min(...values)-margin,hi=Math.max(...values)+margin
 const x=v=>l+(r-l)*v/4096, y=v=>b-(v-lo)*(b-t)/(hi-lo)
 const step=curves.J.points[active].step
 let chart='<svg role="img" aria-label="Development loss across 4,096 updates" viewBox="0 0 '+width+' 226">'
 for(let k=0;k<=4;k++){
   const v=lo+(hi-lo)*k/4
   chart+='<path stroke="#dde6e3" d="M'+l+' '+y(v)+'H'+r+'"/>'+
    '<text y="'+(y(v)+4)+'" x="'+(l-9)+'" text-anchor="end">'+v.toFixed(3)+'</text>'
 }
 for(const u of (width>390?[0,1024,2048,3072,4096]:[0,2048,4096])){
   chart+='<text y="216" x="'+x(u)+'" text-anchor="middle">'+num(u)+'</text>'
 }
 chart+='<path d="M'+x(step)+' '+t+'V'+b+'" stroke="#718b90" stroke-dasharray="4 3"/>'
 trained.forEach((a,i)=>{
   const data=curves[a].points
   const coords=html(data,(p,j)=>(j?'L':'M')+x(p.step)+' '+y(p[metric]))
   chart+='<path d="'+coords+'" fill="none" stroke="'+colors[a]+'" stroke-width="2.5" stroke-dasharray="'+
    ['none','6 4','2 3'][i]+'"/>'+html(data,(p,j)=>'<circle cx="'+x(p.step)+'" cy="'+y(p[metric])+
     '" r="'+(j===active?5:2.25)+'" stroke="white" stroke-width=".75" fill="'+colors[a]+'"><title>'+
      names[a]+' · '+num(p.step)+' · '+p[metric].toFixed(5)+'</title></circle>')
 })
 host.innerHTML=chart+'</svg>'
 $('snapshot').textContent='Update '+num(step)+' · '+trained.map(a=>a+' '+curves[a].points[active][metric].toFixed(5)).join(' · ')
}
$('stage').onchange=compare
$('article').onchange=$('unit').onchange=depth
$('view').onchange=$('document').onchange=masked
$('measure').onchange=$('sample').onchange=dimensions
$('panel').onchange=tasks
$('loss').onchange=$('step').onchange=plot
$('legend').innerHTML=html(trained,a=>'<b style="color:'+colors[a]+'">'+names[a]+'</b>')
for(const id of ['article','document']){
 $(id).add(new Option('All 44 articles','all'))
 articles.forEach(r=>$(id).add(new Option('Article '+r.article,r.article)))
}
panels.forEach((p,i)=>$('panel').add(new Option(p.label,i)))
curves.J.points.forEach((p,i)=>$('step').add(new Option(num(p.step),i)))
$('step').value=curves.J.points.findIndex(p=>p.step===curves.J.step)
window.addEventListener('resize',plot)
summary()
compare()
depth()
masked()
dimensions()
tasks()
plot()
</script></html>"""


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python page.py OUT")
    folder = Path(sys.argv[1])
    raw = json.dumps(payload(folder), separators=(",",":"), allow_nan=False)
    (folder/"index.html").write_text(HTML.replace("PAYLOAD",raw.replace("<",r"\u003c")), encoding="utf-8")
