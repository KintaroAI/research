"""Build an offline F662 lookup explorer from signed-off F656 and F662 files."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from .audit import load,require
from .cue_index import READERS,SELECTORS,archives,parse
from .cue_score import evaluate
from .cue_search import MIXED,decode,source
from .model import digest


# Pin every posting and E5 rank independently of timing and run paths.
RANKS = "4597c5bb57676204654c5b7e4dd88416b849020c076dd3a7d7ce0effdd903cfb"


def evidence(mixed,out):
    source(mixed)
    report = load(out/"audit.json")
    require(report["mixed_sha256"]==MIXED and report["passed"] and
            set(report["files"])=={"archive.json","queries.npy","qualification.json","ranks.json","summary.json"}
            and all(digest(out/k)==v for k,v in report["files"].items()),"changed source files")
    raw = load(out/"archive.json")
    ranks = load(out/"ranks.json")["rankings"]
    token = json.dumps(ranks,sort_keys=True,separators=(",",":")).encode()
    require(sha256(token).hexdigest()==RANKS,"F662 rankings")
    rows = load(mixed/"test.json")["rows"]
    text = decode(mixed)
    events = text["Text"]
    require(raw==archives() and len(rows)==8192 and events==load(mixed/"events.json")
            and set(ranks)==set(SELECTORS),"archive or method coverage")
    prompts = [rows[i]["suffix"] for i in (0,1)]
    for j,r in enumerate(rows):
        require((r["event"],r["role"],r["suffix"])==(events[j//2],j%2,prompts[j%2]),
                (j,"answer address"))
    scores,panels = evaluate(raw,rows,events,ranks)
    require(scores==report["scores"]==load(out/"summary.json")["scores"] and
            len(panels["Aligned"])==512 and int(panels["Aligned"].sum())==418,
            "displayed totals do not match the audit")
    cues = [parse(q) for q in raw["questions"]]
    require(len(set(cues))==128 and all(len(v)==1 for row in ranks["Text"] for v in row),
            "cue identities")
    gold = [r["gold"] for r in rows]
    for j,(_,_,role) in enumerate(cues):
        answers = [gold[2*pool[ranks["Text"][a][j][0]]+role] for a,pool in enumerate(raw["pools"])]
        require(len(set(answers))==16 and all(answers.count(k)==4 for k in answers),"answer balance")
    return dict(**raw,cues=cues,gold=gold,words=text,ranks=ranks,scores=scores,prompts=prompts,
                outputs={m:[r["pred"][m] for r in rows] for m in READERS})


PAGE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>One cue, sixteen answers · F662</title>
<style>
*{box-sizing:border-box}
:root{--ink:#193534;--muted:#506764;--teal:#006b60;--line:#cbd8d2;--surface:#fffefa;
 --good:#00685e;--bad:#a63920;--tint:#d9efe5;--warm:#fbe4d7;--mono:ui-monospace,monospace}
body{margin:auto;max-width:1352px;padding:clamp(12px,2.6vw,34px);background:#f4f5ef;color:var(--ink);
 font:15px/1.42 system-ui,sans-serif;font-variant-numeric:tabular-nums}
h1,h2,h3,p{margin:0}
h1{font:500 clamp(34px,4.2vw,56px)/1.05 Georgia,serif;letter-spacing:-.046em}
h2{font-size:20px;letter-spacing:-.025em}h3{font-size:16px}
header,.line,.steps,.legend,.answers,.metric,.pathhead{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
header,.line,.pathhead{justify-content:space-between}
header{border-top:3px solid var(--ink);padding-top:10px}
header,.tag{font:700 12px/1.32 var(--mono);text-transform:uppercase;letter-spacing:.085em}
.hero{display:grid;grid-template-columns:auto minmax(320px,43%);align-items:center;gap:18px;margin:21px 0}
.hero p{color:var(--muted);font-size:15px}
button,select{color:inherit;font:inherit;font-weight:560;cursor:pointer;border-radius:7px;padding:7px 10px;
 border:1px solid #98aaa4;background:var(--surface);max-width:100%;min-height:37px}
button:hover,select:hover{border-color:var(--teal);background:#ecf6f0}
button:disabled{opacity:.5;cursor:default}
button:focus-visible,select:focus-visible,summary:focus-visible,a:focus-visible{outline:3px solid #2274bb;outline-offset:2px}
.panel{background:var(--surface);border:1px solid var(--line);border-radius:14px;padding:clamp(13px,1.5vw,21px);min-width:0}
.lead{background:#153f3c;color:white;padding:16px 21px;border-radius:14px}
.lead .line{gap:14px}
.lead p{color:#bfe3da;font-size:13px}
.cue{font:500 clamp(21px,2.1vw,29px)/1.3 Georgia,serif;display:flex;flex-wrap:wrap;align-items:center;gap:7px}
.cue select{border:1px solid #79a59e;color:white;background:#235650;font:inherit;
 padding:5px 7px 5px 10px;min-height:42px}
.lead .tag{margin-bottom:6px;color:#bfe3da}
.examples{display:flex;align-items:end;gap:6px;max-width:100%;flex-wrap:wrap}
.examples label{display:grid;min-width:0}
.examples select,.examples button{color:var(--ink);font-size:14px;min-height:42px}
.examples select{width:215px}
#nextCase{padding-inline:15px;background:#d1edd6;border-color:#d1edd6}
#nextCase:hover{background:white}
.prefs{display:flex;align-items:center;gap:17px;flex-wrap:wrap;margin:14px 2px}
.prefs label{display:flex;gap:8px;align-items:center;flex-wrap:wrap;font-size:14px;color:var(--muted)}
.prefs select{font-size:14px;color:var(--ink)}
.prefs .hint{margin-left:auto}
main{display:grid;grid-template-columns:minmax(500px, .93fr) minmax(0,1.12fr);gap:16px;align-items:start}
.hint,footer,.meta,.legend,summary{color:var(--muted);font-size:13px}
.hint{margin-top:4px}
small{font:600 12px var(--mono)}
.good{color:var(--good)}
.bad{color:var(--bad)}
.legend{gap:8px 16px;margin-top:12px}
.legend b{font-size:16px}
.maps{margin-top:13px}
.map{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:4px;margin:6px 0 13px}
.tile{display:grid;gap:4px;text-align:center;align-content:center;justify-items:center;min-height:46px;
 border:1px solid #d3ded6;border-radius:6px;background:#f6f7f3;color:var(--ink);padding:4px 0;min-width:0;
 font-size:12px;letter-spacing:-.02em}
.tile:hover{background:var(--tint)}
.tile[aria-pressed="true"]{background:var(--ink);border-color:var(--ink);color:white;box-shadow:0 0 0 2px #87c7b6}
.marks{display:flex;gap:3px;font:700 12px/16px system-ui}
.marks i{font-style:normal;width:18px;border-radius:4px;background:var(--tint);color:var(--good)}
.marks .bad{background:var(--warm);color:var(--bad)}
.tag{font-size:11px;color:var(--muted)}
.metric{justify-content:space-between;border-top:1px solid var(--line);padding-top:10px;font-size:14px}
.metric b{font:700 14px var(--mono)}
.jump{display:none}
.steps{gap:5px}.steps button{font-size:19px;line-height:1;min-width:40px;min-height:39px}
#archive{width:66px;padding:5px 7px}
.truth{padding:12px 14px;background:#e4f1e9;border-left:4px solid var(--teal);margin:12px 0;border-radius:0 8px 8px 0}
.truth .line{align-items:baseline}
#event{display:block;margin-top:3px;font-size:17px;font-weight:560}
#expected{font:600 17px/1.2 Georgia,serif;color:var(--teal)}
.prompt{font-size:14px;margin:9px 0 13px}
#prompt{font-style:italic;color:var(--muted)}
.paths{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
.path{border:1px solid var(--line);border-radius:10px;min-width:0;padding:13px}
.pathhead{align-items:baseline;gap:3px}
.pathhead small{font-size:12px}
.choice{font-weight:590;margin-top:9px;min-height:3em;font-size:14px}
.answers{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin:10px 0}
.answers div{padding:7px 8px;background:var(--tint);border-radius:6px}
.answers .bad{background:var(--warm)}
.answers span{font:600 11px/1.3 system-ui;display:block}
.answers strong{font-size:16px}
.extra{font-size:13px;margin-top:7px;overflow-wrap:anywhere}
.detail{border-top:1px solid var(--line);margin-top:10px;padding-top:8px}
summary{cursor:pointer;font-weight:620;color:var(--teal)}
summary:hover{text-decoration:underline}
.candidate{margin-top:7px;font-size:13px}
.route{font-size:13px;color:var(--muted);min-height:2.85em}
#explain{font-size:14px;margin-top:13px;padding-top:10px;border-top:1px solid var(--line)}
a{color:var(--teal);font-weight:600}
.overview{margin-top:16px}
.totals{display:grid;gap:1px;margin:12px 0 10px}
.result{display:grid;grid-template-columns:1.4fr repeat(5,1fr);align-items:center;text-align:right;gap:8px;
 padding:8px 11px;border-top:1px solid #dbe2dc;font-size:14px}
.result.current{background:#e9f3ed}
.result span:first-child{text-align:left;font-weight:650}
.result strong{display:block;font:650 15px/1.5 var(--mono)}
.result small{display:none}
.result.heading{font-size:12px;color:var(--muted);border:0}
.result .mainstat{color:var(--teal)}
.legendline{border-top:1px solid var(--line);margin-top:10px;padding-top:10px}
footer{margin:14px 2px 0;display:grid;grid-template-columns:1fr 1fr;gap:18px}
.sr{position:absolute;left:-10000px;width:1px;height:1px;overflow:hidden}
@media(max-width:1110px){main{grid-template-columns:minmax(0,1fr) minmax(0,1.1fr)}
 .map{gap:3px}.tile{font-size:11px}.hero{grid-template-columns:1fr 1fr}.prefs .hint{margin:0}
 .path{padding:10px}.paths{gap:7px}.answers div{padding:6px}}
@media(max-width:970px){main{grid-template-columns:1fr}.inspection{grid-row:1}.jump{display:inline}
 .tile{font-size:14px}.prefs .hint{display:none}.hero{grid-template-columns:1fr;gap:8px;margin:16px 0}
 .lead{padding:14px}.prefs{gap:7px 15px}.path{padding:12px}
 .result{gap:4px;padding:7px 4px}.result strong{font-size:14px}}
@media(max-width:700px){body{font-size:14px}header{font-size:10px;gap:3px}.lead .line{gap:11px}
 .tile{font-size:12px}.prefs label{display:grid;gap:2px;min-width:0;font-size:12px}
 .prefs{display:grid;grid-template-columns:1fr 1fr;margin:11px 0}.prefs select{font-size:14px;min-width:0;padding-inline:5px}
 .hero p{font-size:14px}.steps{gap:4px}.steps button{min-width:36px;padding-inline:7px}
 .result{grid-template-columns:repeat(3,minmax(0,1fr));text-align:left;gap:5px 8px;padding:9px}
 .result small{display:block;font:500 11px/1.2 system-ui;color:var(--muted)}
 .result.heading{display:none}.result span:first-child{grid-column:1/-1}.result strong{font-size:15px}
 .tile{min-height:47px}footer{grid-template-columns:1fr;gap:9px}}
@media(max-width:520px){.paths{grid-template-columns:1fr}.choice,.route{min-height:0}
 .map{grid-template-columns:repeat(4,minmax(0,1fr));gap:5px}.tile{font-size:13px}
 .tile{gap:2px}
 .marks{gap:2px}.marks i{width:15px}.cue{font-size:20px;gap:5px}
 .cue select{font-size:19px;min-height:36px}.examples{flex-wrap:nowrap;width:100%}
 .examples select{width:100%;min-width:0;padding-left:6px}.examples label{flex:1}
 .examples button{padding:6px;min-height:38px}.examples select{min-height:38px}
 #nextCase{padding-inline:10px}.hero{margin:14px 0}.prefs .jump{display:none}
 .truth{margin:10px 0}.truth .line{gap:5px}.truth #event{font-size:15px}
 #archive{width:59px}.prompt{font-size:13px}.inspection h2{font-size:18px}}
@media(min-width:360px) and (max-width:540px){
 .paths{grid-template-columns:repeat(2,minmax(0,1fr));gap:7px}
 .path{padding:8px}.pathhead{display:block}.path h3{font-size:14px}.pathhead small{font-size:11px}
 .route{font-size:12px;min-height:3em;margin-top:5px}.choice{font-size:13px;min-height:4.3em}
 .answers{grid-template-columns:1fr;gap:4px}.answers div{display:flex;align-items:center;justify-content:space-between}
 .answers strong{font-size:13px}.extra{font-size:12px}.candidate,summary{font-size:12px}
}
@media(max-width:445px){.cue{display:block;line-height:2.15}.cue select{margin:1px 0}}
</style>
</head>
<body>
<header><span>F662 &nbsp; / &nbsp; ASSOCIATIVE MEMORY</span><span>8,192 LOOKUPS</span></header>
<div class="hero"><h1>One cue, sixteen answers</h1>
<p>Each archive holds 64 synthetic box transfers. Switch archives to see how the answer to one question changes. A hand-written grammar turns stored words into role keys.</p></div>
<section class="lead" id="cue">
 <div class="line">
  <div>
   <div class="tag">Change the question</div>
   <div class="cue">Who <select id="role" aria-label="Requested role"><option value="0">gave</option><option value="1">received</option></select> the
   <select id="color" aria-label="Box color"><option>red</option><option>white</option></select> box <span id="prep">to</span> <span><select id="name" aria-label="Known person"></select>?</span></div>
  </div>
  <div class="examples"><label><span class="tag">Find an example</span><select id="example"></select></label><button id="nextCase">Next →</button></div>
 </div>
</section>
<div class="prefs">
 <label>Compare E5 with<select id="method"></select></label>
 <label>Both paths use<select id="reader"></select></label>
 <span class="hint">Only the first selected event goes to the reader.</span>
</div>
<main>
 <section class="panel" id="archives">
  <div class="line"><h2>Same question, 64 archives</h2><a class="jump" href="#focus">View choice ↑</a></div>
  <p class="hint">Pick a tile to change the archive. Each name is the correct answer for that archive. Each of 16 answers occurs four times.</p>
  <div class="legend"><span id="markKey"></span><span class="good"><b>✓</b> Right event and answer</span><span class="bad"><b>×</b> Miss</span></div>
  <div class="maps">
   <div class="tag">Archives 01–32 &nbsp; · &nbsp; gave or received</div><div id="mapA" class="map"></div>
   <div class="tag">Archives 33–64 &nbsp; · &nbsp; handed or took</div><div id="mapB" class="map"></div>
  </div>
  <div class="metric" id="cueStats"></div>
 </section>
 <section class="panel inspection" id="focus">
  <div class="line"><h2 id="selection">Archive</h2><div class="steps">
  <button id="prev" aria-label="Previous archive">←</button>
  <select id="archive" aria-label="Archive"></select>
  <button id="next" aria-label="Next archive">→</button></div></div>
  <p class="hint" id="where"></p>
  <div class="truth"><div class="line"><span class="tag" id="target"></span><span id="expected"></span></div><div id="event"></div>
  <div id="stored" class="extra"></div></div>
  <p class="prompt"><b>Qwen gets the selected event and this question</b><br><span id="prompt"></span></p>
  <div class="paths" id="paths"></div>
  <p id="explain" aria-live="polite"></p>
  <p class="hint"><a class="jump" href="#archives">Explore the 64 archives ↓</a></p>
 </section>
</main>
<section class="panel overview">
 <div class="line"><h2>All 8,192 lookups</h2><span class="meta" id="scope"></span></div>
 <div class="totals" id="totals"></div>
 <details id="comparison"><summary>Show the six other lookup rules</summary><div class="totals" id="controls"></div></details>
 <p class="hint legendline">“In first 4” counts cases where the right event appears among the first four choices.
 “Both” requires the first address and Qwen’s answer to be right. “All 16” counts complete groups with both right on all 16 questions about one pair and color across two wordings. There are 512 groups.</p>
 <p class="hint" id="baseline"></p>
 <p class="hint">Aligned and Prior are two ways of reconstructing the sentence from its E5 vector. Aligned also uses the original vector to recover each name. Role keys use Aligned words. Prior keys use Prior words.</p>
</section>
<footer>
 <p>Exact E5 compares the cue vector to every event vector. The role index uses the person named in the cue, the box color and that person’s role. Event addresses run from 0 to 63 within each supplied archive.</p>
 <p>The page replays F656 responses from frozen Qwen2.5-3B-Instruct. Tied answers count as errors. This test covers two colors, fixed sentence templates and a manually specified grammar in constructed pools.</p>
</footer>
<span id="status" class="sr" aria-live="polite"></span>
<script>
const D=__DATA__
const $=id=>document.getElementById(id)
const fmt=n=>n.toLocaleString('en-US'), pad=n=>String(n).padStart(2,'0')
const labels={E5:'Exact E5',Aligned:'Role keys',Prior:'Prior keys',NoRole:'Omit role',NoColor:'Omit color',Reverse:'Reverse role',Text:'True text keys',First:'First address'}
const inputs={Aligned:'Aligned words',Prior:'Prior words',Text:'Original text'}
const options=(el,items)=>el.replaceChildren(...items.map(([id,title])=>new Option(title,id)))
const names=Array.from(new Set(D.cues.map(t=>t[0]))).sort()
options($('name'),names.map(x=>[x,x]))
options($('method'),Object.entries(labels).slice(1))
options($('reader'),Object.entries(inputs))
options($('archive'),D.pools.map((_,i)=>[i,pad(i+1)]))
let a=0,q=0,method='Aligned',reader='Aligned'
const safe=v=>String(v).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
function choice(pool,question,key){
 const found=D.ranks[key][pool][question]
 const id=found[0], idx=D.ranks.Text[pool][question][0]
 const target=D.pools[pool][idx],role=D.cues[question][2],expected=D.gold[2*target+role]
 const event=D.pools[pool][id],empty=found.length===0
 const answer=empty?undefined:D.outputs[reader][2*event+role]
 const correct=answer===expected,address=id===idx
 return {found,id,idx,event,target,expected,role,empty,answer,correct,address,both:correct&&address}
}
const tests={
 all:['All cases',()=>true],
 win:['Alternative only',(l,r)=>!l.both&&r.both],
 both:['Both work',(l,r)=>l.both&&r.both],
 reverse:['Only E5 works',(l,r)=>l.both&&!r.both],
 wrong:['Wrong lookup',(l,r)=>!r.address&&!r.empty],
 empty:['No match',(l,r)=>r.empty],
 multiple:['Multiple matches',(l,r)=>r.found.length>1],
 read:['Reader miss',(l,r)=>r.address&&!r.correct],
 lucky:['Name only',(l,r)=>[l,r].some(x=>x.correct&&!x.address)],
 miss:['Both miss',(l,r)=>!l.both&&!r.both]
}
let examples={}
function makeExamples(){
 examples=Object.fromEntries(Object.keys(tests).map(x=>[x,[]]))
 for(let j=0;j<128;j++)for(let i=0;i<64;i++){
  const l=choice(i,j,'E5'),r=choice(i,j,method)
  for(const [key,[_,test]] of Object.entries(tests))if(test(l,r))examples[key].push(j*64+i)
 }
 const keep=$('example').value
 options($('example'),Object.entries(tests).filter(([k])=>examples[k].length)
  .map(([k,[name]])=>[k,(k==='win'?'Only '+labels[method]:name)+' · '+fmt(examples[k].length)]))
 $('example').value=examples[keep]?.length?keep:'all'
}
function findExample(fromStart=false){
 const ids=examples[$('example').value]
 const mark=fromStart?-1:q*64+a
 const id=ids.find(i=>i>mark)??ids[0]
 q=Math.floor(id/64)
 a=id%64
 draw()
}
function manual(){ $('example').value='all';draw() }
function setArchive(i){a=(i+64)%64;manual()}
function setCue(){
 q=D.cues.findIndex(([name,color,r])=>name===$('name').value&&color===$('color').value&&r===+$('role').value)
 manual()
}
for(const id of ['role','color','name'])$(id).onchange=setCue
$('archive').onchange=()=>setArchive(+$('archive').value)
$('prev').onclick=()=>setArchive(a-1)
$('next').onclick=()=>setArchive(a+1)
$('nextCase').onclick=()=>findExample()
$('example').onchange=()=>findExample(true)
$('reader').onchange=$('method').onchange=()=>{
 method=$('method').value
 reader=$('reader').value
 makeExamples()
 manual()
}
function mark(value){return '<i class="'+(value?'good':'bad')+'">'+(value?'✓':'×')+'</i>'}
const tiles=D.pools.map((_,i)=>{
 const button=document.createElement('button')
 button.className='tile'
 button.onclick=()=>{
  setArchive(i)
  if(matchMedia('(max-width:970px)').matches)$('cue').scrollIntoView()
 }
 $(i<32?'mapA':'mapB').append(button)
 return button
})
function map(){
 let first=0,second=0
 tiles.forEach((el,i)=>{
  const l=choice(i,q,'E5'),r=choice(i,q,method)
  first+=Number(l.both);second+=Number(r.both)
  el.innerHTML='<span>'+safe(r.expected)+'</span><span class="marks">'+mark(l.both)+mark(r.both)+'</span>'
  el.title='Archive '+pad(i+1)+' · '+r.expected+' · E5 '+(l.both?'correct':'miss')+' · '+labels[method]+' '+(r.both?'correct':'miss')
  el.setAttribute('aria-label',el.title)
  el.setAttribute('aria-pressed',String(a===i))
 })
 $('markKey').textContent='Left E5 · Right '+labels[method]
 $('cueStats').innerHTML='<span>Event and answer correct</span><span>E5 <b>'+first+'/64</b> &nbsp; '+labels[method]+' <b>'+second+'/64</b></span>'
}
function keySource(k){return k==='Prior'||k==='Text'?k:'Aligned'}
function route(k,r){
 if(k==='E5')return 'Scanned 64 events · Target '+(r.found.includes(r.idx)?'ranked '+(r.found.indexOf(r.idx)+1):'outside first four')
 if(k==='First')return 'Always selects local address 0.'
 const [name,color,role]=D.cues[q]
 const fields=[name]
 if(k!=='NoColor')fields.push(color)
 if(k!=='NoRole')fields.push(((k==='Reverse')?!role:!!role)?'giver':'receiver')
 return fields.join(' · ')+'<br>'+r.found.length+(r.found.length===1?' match':' matches')+(r.found.length>1?' · First address wins':'')
}
function verdict(label,value,hit){
 return '<div class="'+(hit?'good':'bad')+'"><span>'+label+'</span><strong>'+safe(value)+' '+(hit?'✓':'×')+'</strong></div>'
}
function path(k,r){
 const title=labels[k]
 let html='<article class="path" data-method="'+k+'"><div class="pathhead"><h3>'+title+'</h3>'+
  '<small class="'+(r.both?'good':'bad')+'">'+(r.both?'Both right':r.empty?'No match':r.address?'Reader miss':'Address miss')+'</small></div>'
 html+='<p class="route">'+route(k,r)+'</p>'
 html+='<div class="choice">'+(r.empty?'No event selected':safe(D.words.Text[r.event]))+'</div>'
 html+='<div class="answers">'+verdict('Address',r.empty?'None':'#'+r.id,r.address)+verdict('Qwen',r.empty?'Skipped':r.answer??'Tie',r.correct)+'</div>'
 if(!r.empty){
  const stored=D.words[reader][r.event],original=D.words.Text[r.event]
  if(k!=='E5'&&k!=='First'){
   const indexed=D.words[keySource(k)][r.event]
   if(indexed!==stored&&indexed!==original)html+='<div class="extra"><b>Index saw</b> '+safe(indexed)+'</div>'
  }
  html+='<p class="extra">'+(stored===original?'Qwen saw this wording.':'<b>Qwen saw</b> '+safe(stored))+'</p>'
  if(r.found.length>1){
   const list=r.found.map(i=>'<div class="candidate'+(i===r.idx?' good':'')+'"><b>#'+i+(i===r.idx?' ✓':'')+'</b> '+safe(D.words.Text[D.pools[a][i]])+'</div>')
   html+='<details class="detail"><summary>'+(k==='E5'?'View E5’s top four':'View matching events')+'</summary>'+list.join('')+'</details>'
  }
 }
 return html+'</article>'
}
function message(l,r){
 const m=labels[method]
 if(r.empty)return m+' found no matching event. Qwen received no input on this path.'
 if(r.correct&&!r.address)return m+' returned the expected name from another event. The address check catches this error.'
 if(!r.address&&r.found.includes(r.idx))return 'Several events match. '+m+' takes the lowest local address, so the correct event is skipped.'
 if(!r.address&&r.id===l.id)return 'Both searches selected the same wrong event. Qwen received the same wording on both paths.'
 if(!r.address)return m+' chose a different event. Only the first address is used for answering.'
 if(!r.correct)return m+' found the correct event. '+(r.answer===null?'Qwen tied on its top two tokens.':'Qwen gave a different name.')
 if(l.correct&&!l.address)return 'E5 led to the right name through the wrong event. Only '+m+' got both right.'
 if(!l.address&&['Aligned','Prior','Text'].includes(method)){
  const [name,color,role]=D.cues[q],event=D.words.Text[l.event]
  const opposite=D.gold[2*l.event+role]===name
  if(opposite&&event.split(' ')[3]===color){
   const subject=role?'giver':'receiver'
   return 'Both events mention '+name+' and the '+color+' box. The cue needs '+name+' as the '+subject+'. E5 picked the opposite direction.'
  }
 }
 if(!l.address&&l.found.includes(l.idx))return 'The correct event is in E5’s top four. E5 selects the first one, so the reader gets a different event.'
 if(!l.address)return 'E5 missed the correct event even in its top four. '+m+' selected the right address.'
 return 'Both lookups reach the correct event. Qwen gives the expected name.'
}
function summary(){
 const headings=['Address','In first 4','Answer','Both','All 16']
 const head='<div class="result heading"><span>Lookup</span>'+headings.map(x=>'<span>'+x+'</span>').join('')+'</div>'
 function row(key,active){
  const m=D.scores[key],v=m.readers[reader]
  const stats=[m.address,m.at4,v.correct,v.grounded,v.joint]
  return '<div class="result'+(active?' current':'')+'" data-score="'+key+'"><span>'+labels[key]+'</span>'+
   stats.map((n,j)=>'<span class="'+(j>=3?'mainstat':'')+'"><small>'+headings[j]+'</small><strong>'+fmt(n)+'</strong></span>').join('')+'</div>'
 }
 $('totals').innerHTML=head+row('E5',false)+row(method,true)
 $('controls').innerHTML=head+Object.keys(labels).filter(k=>k!==method&&k!=='E5').map(k=>row(k,false)).join('')
 $('scope').textContent='Qwen input · '+inputs[reader]
 const single=D.scores[method]
 $('baseline').textContent=labels[method]+' had '+fmt(single.empty)+' empty results'+(method==='First'?'.':' and '+fmt(single.ambiguous)+' lookups with multiple matching events.')+
 ' With the correct address supplied, Qwen solved '+D.scores.Text.readers[reader].joint+' of 512 complete groups using '+inputs[reader].toLowerCase()+'.'
}
function draw(){
 const [name,color,role]=D.cues[q]
 $('name').value=name
 $('color').value=color
 $('role').value=String(role)
 $('prep').textContent=role?'from':'to'
 $('archive').value=String(a)
 const left=choice(a,q,'E5'),right=choice(a,q,method)
 $('selection').textContent='Archive '+pad(a+1)
 $('where').textContent=D.questions[q]
 $('target').textContent='Correct event #'+right.idx
 $('expected').textContent='Answer · '+right.expected
 $('event').textContent=D.words.Text[right.target]
 const indexed=D.words[keySource(method)][right.target]
 const different=method!=='First'&&indexed!==D.words.Text[right.target]
 $('stored').hidden=!different
 $('stored').textContent=different?'Words used to index this event — '+indexed:''
 $('prompt').textContent='“'+D.prompts[role]+'”'
 $('paths').innerHTML=path('E5',left)+path(method,right)
 $('explain').textContent=message(left,right)
 $('status').textContent=$('where').textContent+' '+$('expected').textContent
 map()
 summary()
}
makeExamples()
q=D.questions.indexOf('Who gave the red box to Sarah?')
a=0
draw()
</script>
</body>
</html>
'''


def run(mixed,out,page):
    data = evidence(mixed,out)
    payload = json.dumps(data,separators=(",",":"),allow_nan=False).replace("<",r"\u003c")
    require(PAGE.count("__DATA__")==1,"page template")
    html = PAGE.replace("__DATA__",payload)
    require(html.count("<script>")==html.count("</script>")==1 and
            "src=" not in html and "fetch(" not in html,"standalone viewer")
    page.write_text(html,encoding="utf-8")
    print("F662 archived lookup explorer",page,page.stat().st_size,"bytes")


if __name__=="__main__":
    if len(sys.argv)!=4:
        sys.exit("usage: python -m e5_memory.cue_page MIXED OUT PAGE")
    run(*map(Path,sys.argv[1:]))
