"""Offline comparison of F627–629. Only saved prompts, outputs and small summaries."""
import json
from pathlib import Path
import sys


BASE = ("Text","Empty","TextOpposite")
MAIN = (*BASE,"Soft","Reverse","Opposite")
AXES = ("order","verb","role","assignment","display")
PRONOUN = "Which city did that person visit? Reply with just the city name."


def check(ok, where):
    if not ok:
        raise ValueError(where)


def load(path):
    return json.loads(path.read_text())


def measure(rows, name):
    """Count occurrences, separately checking first ties and correct chains."""
    owners = [r["first"][name] == r["person"] for r in rows]
    cities = [r["first"][name] is not None and r["pred"][name] == r["gold"] for r in rows]
    chains = [a and b for a,b in zip(owners,cities)]

    def panels(bits):
        return [all(bits[i:i+32]) for i in range(0,len(bits),32)]

    result = dict(owner=sum(owners),final=sum(cities),both=sum(chains),
                  panels=sum(panels(cities)),both_panels=sum(panels(chains)),n=len(rows),
                  reversal_pairs=sum(v and cities[i^16] for i,v in enumerate(cities) if not i&16))
    for key in AXES:
        result[key] = [sum(int(hit) for r,hit in zip(rows,cities) if r[key] == j) for j in (0,1)]
    return result, panels(cities)


def section(prior, out, split, vocabulary, previous=None):
    data = load(out/(split+".json"))
    original = load(prior/(split+".json"))
    pilot = split == "pilot"
    rows, stats = data["rows"], data["scores"]
    methods = BASE if pilot or not data["qualified"] else MAIN
    check(set(methods) == set(stats) and len(rows) == (512 if pilot else 4096), (split,"coverage"))
    owners = original["owner"]["rows"]
    check(len(owners)*4 == len(rows), "owner count")
    panels = {}
    for name in methods:
        counts, panels[name] = measure(rows,name)
        check(all(stats[name][k] == v for k,v in counts.items()), (split,name,"score"))
    check(data["qualified"] == all(data["gates"].values()), "text controls")
    if "Soft" in stats:
        for name,pair in data["pairs"].items():
            hits = zip(panels["Soft"],panels[name])
            kept, gained, lost = 0,0,0
            for first,second in hits:
                kept += first and second
                gained += first and not second
                lost += second and not first
            check((pair["retained"],pair["gained"],pair["lost"]) == (kept,gained,lost),
                  (name,"matched panels"))
        success = (stats["Soft"]["both"] >= .7*len(rows) and
                   2*data["pairs"]["Text"]["retained"] >= stats["Text"]["panels"] and
                   all(data["pairs"][k]["ci95_pp"][0] > 0 for k in ("Empty","Opposite","Reverse")))
        check(data["passed"] == success, "main decision")
    output = []
    for i,r in enumerate(rows):
        owner = owners[i//4]
        coord = tuple(r[k] for k in AXES)
        check(coord == tuple((i >> j)&1 for j in range(4,-1,-1)) and r["panel"] == i//32
              and owner["event"] == r["event"] and owner["gold"] == r["person"]
              and all(owner[k] == r[k] for k in ("order","verb","role","panel")), (i,"panel"))
        lines = r["suffix"].splitlines()
        visits = [s.removesuffix(".").split(" visited ") for s in lines[:2]]
        check(len(lines) == 3 and lines[2].endswith(PRONOUN)
              and dict(visits)[r["person"]] == r["gold"], (i,"visit mapping"))
        record = dict(event=r["event"], ask=owner["suffix"], visits=lines[:2],
                      person=r["person"], gold=r["gold"], answers={})
        for name in methods:
            token = r["emitted"][name]
            cue = r["cue"][name]
            first = r["first"][name]
            source = owners[(i//4)^4] if name in ("TextOpposite","Reverse","Opposite") else owner
            read = {"TextOpposite":"Text","Reverse":"Soft","Opposite":"Soft"}.get(name,name)
            check(source["pred"][read] == first and source["top"][read][0][0] == token
                  and vocabulary[str(token)] == dict(word=cue, spaced=r["inserted"][name])
                  and (first is None or first == cue)
                  and r["question"][name] == PRONOUN.replace("that person",cue), (i,name,"generated cue"))
            record["answers"][name] = dict(first=first,cue=cue,pred=r["pred"][name],
                question=r["question"][name],token=token,inserted=r["inserted"][name])
        if pilot:
            one, two = original["city"]["rows"][i], previous["rows"][i]
            check(all(one[k] == two[k] == r[k] for k in (*AXES,"panel","event","suffix","gold"))
                  and all(two[k] == r[k] for k in ("person","first","emitted")), (i,"pilot alignment"))
            record.update(single=one["suffix"], direct=one["pred"]["Text"], pronoun=two["pred"]["Text"])
        output.append(record)
    result = dict(rows=output, stats=stats, pairs=data["pairs"], passed=data["passed"],
                  qualified=data["qualified"])
    if pilot:
        old = original["city"]["scores"]["Text"]
        prev = previous["scores"]["Text"]
        check((old["rows"],prev["final"],stats["Text"]["final"]) == (382,298,487)
              and sum(r["direct"] == r["gold"] for r in output) == old["rows"]
              and measure(previous["rows"],"Text")[0]["final"] == prev["final"], "pilot recount")
        result.update(single=old, pronoun=prev)
    return result


def payload(prior, prev, out):
    words = load(out/"vocabulary.json")
    data = {"pilot":section(prior,out,"pilot",words,load(prev/"pilot.json"))}
    if (out/"test.json").is_file():
        data["test"] = section(prior,out,"test",words)
    return data


HTML = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>F629 · Asking about the name the reader gave</title>
<style>
*{box-sizing:border-box}
body{margin:0;color:#163140;background:#f6f5ef;font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1100px,92%);margin:auto;padding:2.25rem 0 3rem}
h1,h2,h3{letter-spacing:-.033em;line-height:1.18}
h1{font-size:clamp(2rem,4vw,3rem);margin:.33em 0}
h2{font-size:clamp(1.4rem,3.4vw,1.87rem);margin:1.28em 0 .45em}
h3{font-size:1.06rem;letter-spacing:-.01em;margin:.1rem 0 .55em}
p{max-width:93ch;margin:.58em 0 .91em}
.tag{font-size:.76rem;letter-spacing:.13em;font-weight:770;text-transform:uppercase;color:#006958}
.note,small,footer{font-size:.91rem;color:#495f69}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.8rem;margin:.9rem 0}
article,.panel{background:white;border:1px solid #dce4e0;border-radius:.76rem}
article{padding:1rem;overflow-wrap:anywhere}
#cards strong{font-size:2rem;line-height:1.14}
#cards small{display:block;margin-top:.48rem}
#cards article:first-child{color:white;background:#123d47}
#cards article:first-child small{color:#c8e9de}
#decision{font-weight:660}
button,select{font:inherit;color:inherit;background:white;cursor:pointer;padding:.52rem .67rem;
 max-width:100%;min-width:0;border:1px solid #99b1b2;border-radius:.48rem}
button:disabled{opacity:.52;cursor:default}
button:hover:enabled{border-color:#006354}
:focus-visible{outline:3px solid #b34a1a;outline-offset:3px}
.controls,nav{display:flex;flex-wrap:wrap;align-items:end;gap:.65rem}
.controls{margin:.8rem 0}
label,nav,summary{font-size:.91rem;font-weight:670}
label{display:grid;gap:.3rem;max-width:100%;min-width:0}
.panel{overflow:auto;margin:.8rem 0}
table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:.91rem;text-align:right}
td,th{padding:.6em .78em;border-bottom:1px solid #e1e8e5}
th:first-child{position:sticky;left:0;text-align:left;background:white}
thead th,thead th:first-child{background:#e3ede9}
tbody tr:last-child>*{border-bottom:0}
tr.focus>*,tr.focus th:first-child{background:#d8efe4;color:#084d41}
details,footer{margin-top:1rem;border-top:1px solid #ccdcd6}
summary,a{color:#006555;cursor:pointer}
summary{padding:.64rem 0}
#lab{background:#e5ede9;padding:1rem;border-radius:.86rem}
#lab .grid{grid-template-columns:1fr 1fr}
#lab #axes{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:.53rem}
#lab article{border:0}
#lab article h3{display:flex;justify-content:space-between;gap:.38rem;flex-wrap:wrap}
.message{white-space:pre-line;background:#f2f5f5;border-radius:.46rem;padding:.58rem .65rem;font-size:.94rem}
.reply{text-align:right;margin:.48rem 0 .72rem}
.reply span{display:inline-block;padding:.2rem .62rem;border-radius:.45rem;font-size:.93rem;font-weight:690}
.good{color:#085344;background:#d4efdf}.bad{color:#842e19;background:#ffe2d4}
.word{color:#004e43;background:#d6ede3;border-radius:.25em;padding:.05em .15em;font-weight:670}
#counter{margin-top:.65rem}
#lab small{display:block}
#comparePilot .grid{grid-template-columns:repeat(3,minmax(0,1fr))}
#pilotMeter{display:grid;gap:.52rem}
.bar{display:grid;align-items:center;grid-template-columns:13rem 1fr 6rem;gap:.82rem}
.bar i{height:.85rem;background:#dde7e2;border-radius:1rem;overflow:hidden}
.bar span{height:100%;display:block;background:#496780;border-radius:1rem}
.bar:last-child span{background:#006c59}
.bar b{font-size:.94rem}
footer{padding-top:1rem;margin-top:2rem}
@media(max-width:900px){
 #lab #axes{grid-template-columns:repeat(3,minmax(0,1fr))}
 #comparePilot .grid{grid-template-columns:1fr}
}
@media(max-width:690px){
 main{padding-top:1.4rem}
 .grid,#lab .grid{grid-template-columns:1fr;gap:.6rem}
 #lab #axes{grid-template-columns:repeat(2,minmax(0,1fr))}
 #lab,article{padding:.76rem}
 #cards strong{font-size:1.68rem}
 label{flex:1 1 12rem}
 th,td{font-size:.88rem;padding:.52em}
 .bar{grid-template-columns:1fr auto;gap:.2rem}
 .bar i{grid-row:2;grid-column:1/-1}
}
</style>
<main>
<div class="tag" id="tag"></div>
<h1>Ask about the name the reader gave</h1>
<p>A frozen reader first answers who had a box. A program copies the generated word into a later city question,
even when that word is wrong. Can the reader still get both answers right when it sees a reconstruction of the transfer?</p>
<div class="grid" id="cards"></div>
<p id="decision"></p>
<p class="note" id="scope"></p>
<div id="mainResults" hidden>
<div class="panel" id="overall"></div>
<p class="note">Text supplies the original sentence. Soft supplies a continuous reconstruction from a single E5 vector
at a given address. Each first answer is used in four later requests. A complete panel requires all 32 variations.
A tie at either step fails the city test. A wrong but untied name can still lead to a correct city.</p>
<details><summary>Compare controls and paired city panels</summary>
<div class="panel" id="matched"></div>
<p class="note">Gains and losses compare Soft with each reference on the same panels.
The intervals use 20,000 paired resamples by unordered name pair.
The target requires at least 70% correct chains, retention of half the full Text city panels
and positive lower bounds against Empty, Opposite and Reverse.</p>
<p>Empty omits the event. Opposite replaces the generated name with the one produced for reversed actors.
Reverse changes the recalled event and uses its generated response. Text opposite exchanges the name on original text.</p></details>
</div>

<h2>Follow one request</h2>
<p>Change any field to see the recorded response. Changing the assignment swaps the cities between people.
Changing display order swaps only the two visit lines.</p>
<div class="controls">
<label>Examples<select id="split"></select></label>
<label>Compare with Text<select id="arm"></select></label>
<label>Jump to<select id="filter"></select></label>
<nav aria-label="Move through matching examples"><button id="back">← Previous</button><button id="next">Next →</button></nav>
</div>
<section id="lab">
<div class="controls">
<label>Panel and names<select id="panel"></select></label>
<div id="axes">
<label>Actor order<select id="order"></select></label>
<label>Verb<select id="verb"><option>gave</option><option>received</option></select></label>
<label>Owner role<select id="role"><option>Before</option><option>After</option></select></label>
<label>Assignment<select id="assignment"></select></label>
<label>Display first<select id="display"></select></label>
</div>
</div>
<p class="note" id="counter"></p>
<div aria-live="polite" id="example">
<h3 id="event"></h3>
<div id="truth"></div>
<div class="grid" id="chats"></div>
<div id="contrast"></div>
</div>
<small>Quoted event sentences identify the source. Soft methods receive embeddings at those positions.
The token ID changes when the copied word follows a space. The reader never receives the answer key.</small>
</section>
<div id="disagreement" class="panel"></div>
<p class="note">Disagreements count different owner or city replies on matched requests.
Gains and losses use city correctness relative to Text. Actor pairs require success in both actor orders.</p>

<h2>Why repeat the name?</h2>
<p>Across 512 pilot requests, the same original transfer and visits were used three ways.
In F627 the reader answered only the city question. F628 and F629 first generated the owner’s name.
F629 copied it into the later question in place of “that person”.</p>
<article id="pilotMeter"></article>
<p id="pilotChange"></p>
<div id="pilotSummary" class="panel"></div>
<button id="seePilot">Inspect a pilot disagreement</button>
<div id="comparePilot" hidden>
<h3 id="pilotLabel"></h3>
<div id="threePrompts" class="grid"></div>
</div>
<p class="note">Only F629 tested the main city panel. The change from F627 also changes the number and
timing of questions. The comparison from F628 to F629 holds the earlier generated token and visits fixed.</p>
<details><summary>Break down city accuracy by condition</summary>
<div class="controls">
<label>Selected condition<select id="condition">
<option value="order">Actor order</option><option value="verb">Verb</option><option value="role">Owner role</option>
<option value="assignment">Assignment</option><option value="display">Display order</option>
</select></label>
</div>
<div id="parts" class="panel"></div>
<p class="note">Counts follow the example set selected above. Each condition splits the requests in half.</p></details>
<footer>Frozen Qwen2.5-3B-Instruct · Supplied event address · Open transfer study · No new fitting</footer>
</main>
<script>
const data=PAYLOAD
const $=id=>document.getElementById(id)
const num=x=>x.toLocaleString('en-US')
const pct=(x,n)=>(100*x/n).toFixed(1)+'%'
const html=(items,fn)=>items.map(fn).join('')
const escapeText=x=>{const span=document.createElement('span');span.textContent=x;return span.innerHTML}
const labels={Text:'Text',Soft:'Soft',Empty:'Empty',TextOpposite:'Text opposite',Opposite:'Opposite',Reverse:'Reverse'}
const axes=['order','verb','role','assignment','display']
const methods=['Text','Soft','Empty','TextOpposite','Opposite','Reverse']
const main=data.test&&data.test.stats.Soft
const names=r=>r.event.replace('.','').split(' ').filter((v,i)=>i===0||i===6)
const hit=(r,a)=>r.answers[a].first!==null&&r.answers[a].pred===r.gold
const sum=(rows,fn)=>rows.filter(fn).length
const city=(v,n)=>num(v)+' / '+num(n)
function choices(id,items){
 const el=$(id)
 el.replaceChildren()
 items.forEach(([value,label])=>el.add(new Option(label,value)))
}
function table(id,heading,headers,rows){
 $(id).innerHTML='<table aria-label="'+heading+'"><thead><tr>'+html(headers,h=>'<th scope="col">'+h+'</th>')+
  '</tr></thead><tbody>'+html(rows,([a,...cells])=>'<tr class="'+(a==='Soft'||a==='F629'?'focus':'')+
  '"><th scope="row">'+(labels[a]||a)+'</th>'+html(cells,v=>'<td>'+v+'</td>')+'</tr>')+'</tbody></table>'
}
function overview(){
 const section=main?data.test:data.pilot, n=section.rows.length
 const s=main||section.stats.Text
 $('tag').textContent='F629   /   '+(main?'Main comparison':'Original text pilot')
 const method=main?'Soft':'Text'
 $('cards').innerHTML=html([
  ['Both answers',s.both,n,'Correct owner and city'],
  ['City answer',s.final,n,'Correct city after a unique first token'],
  ['Complete panels',s.panels,n/32,'All 32 city questions correct']
 ],([label,value,total,note])=>'<article><h3>'+method+' · '+label+'</h3><strong>'+num(value)+'</strong> / '+
   num(total)+'<small>'+pct(value,total)+' · '+note+'</small></article>')
 if(!main){
   $('decision').textContent=data.test?'The main text controls stopped the vector comparison.':'Only the original text pilot is available.'
   $('scope').textContent='Reusing a generated name qualified the pilot. The pilot alone cannot establish performance on recalled vectors.'
   return
 }
 $('mainResults').hidden=false
 const t=section.stats.Text, retained=section.pairs.Text.retained
 $('decision').textContent='Soft '+(section.passed?'met':'missed')+' the planned test. It kept '+retained+' of '+t.panels+
   ' complete city panels from Text and added '+section.pairs.Text.gained+'.'
 $('scope').textContent='These '+num(n)+' main requests cross 128 panels with 32 variants each. The program supplies the address and reuses a decoded word. This tests an explicit lookup.'
 table('overall','Main F629 answers',['Input','Owner / request','City / request','Both / request','City panels /128','Both panels /128'],
   methods.map(a=>{const v=section.stats[a];return [a,...[v.owner,v.final,v.both].map(x=>city(x,n)),v.panels,v.both_panels]}))
 table('matched','Soft versus each control',['Soft vs','Kept','Gained','Lost','Net panels','95% interval in points'],
   ['Text','Empty','Opposite','Reverse'].map(a=>{const p=section.pairs[a];return [a,p.retained,p.gained,p.lost,p.gained-p.lost,
    p.ci95_pp.map(x=>(x>0?'+':'')+x.toFixed(2)).join(' to ')]}))
}
const question='Which city did that person visit? Reply with just the city name.'
const message=s=>'<div class="message">'+escapeText(s)+'</div>'
const reply=(v,ok)=>'<div class="reply"><span class="'+(ok?'good':'bad')+'">'+
 escapeText(v??'Tie')+(ok?' ✓':' ×')+'</span></div>'
let rows, stats, arms, match, index=0
function pilotSummary(){
 const p=data.pilot,s=p.stats.Text
 const results=[['F627 · One question',p.single.rows],['F628 · That person',p.pronoun.final],['F629 · Copied name',s.final]]
 $('pilotMeter').innerHTML=html(results,([k,x])=>'<div class="bar"><b>'+k+'</b><i><span style="width:'+
    pct(x,512)+'"></span></i>'+city(x,512)+'</div>')
 const wins=sum(p.rows,r=>hit(r,'Text')&&r.pronoun!==r.gold)
 const losses=sum(p.rows,r=>!hit(r,'Text')&&r.pronoun===r.gold)
 $('pilotChange').textContent='With the name repeated instead of “that person”, the reader gained '+wins+
    ' correct city answers and lost '+losses+' on the same 512 requests.'
 table('pilotSummary','Original text pilots',['Study','Owner','Both answers','Actor pairs /256','City panels /16'],
   [p.single,p.pronoun,s].map((v,i)=>['F'+(627+i),v.owner??'—',v.both??'—',v.reversal_pairs,v.panels]))
}
function chat(r,a,pilot=false){
 const v=r.answers[a], original=a==='Text'||a==='TextOpposite'
 const exchanged=a==='Opposite'||a==='TextOpposite'
 const event=a==='Empty'?'No transfer supplied':(original?'Text · ':'Reconstruction · ')+(a==='Reverse'?rows[index^16].event:r.event)
 const part=message(r.ask)+reply(v.first??('Tie · emitted '+v.cue),v.first===r.person)
 const visits=r.visits.join('\n')+'\n'
 if(pilot){
  $('threePrompts').innerHTML=html([
   ['F627 · One question',message(r.single)+reply(r.direct,r.direct===r.gold)],
   ['F628 · Pronoun',part+message(visits+question)+reply(r.pronoun,v.first!==null&&r.pronoun===r.gold)],
   ['F629 · Name',part+message(visits+v.question)+reply(v.pred,hit(r,a))]
  ],([k,m])=>'<article><h3>'+k+'</h3>'+m+'</article>')
  return
 }
 return '<article><h3>'+labels[a]+'</h3><p>'+escapeText(event)+'</p>'+
  (exchanged?'<small>First reply substituted from the opposite actor order.</small>':'')+
  part+message(visits+v.question)+reply(v.pred,hit(r,a))+'<small>Copied “'+escapeText(v.cue)+
  '” · token '+v.token+' → '+v.inserted+' after a space</small></article>'
}
function parts(){
 const key=$('condition').value
 const labels={order:['Original','Swapped'],verb:['Gave','Received'],role:['Before','After'],
  assignment:['First mapping','Swapped cities'],display:['First ordering','Reversed lines']}
 table('parts','Condition breakdown',['Input',...labels[key]],arms.map(a=>[a,...stats[a][key].map(x=>city(x,rows.length/2))]))
}
function draw(){
 const r=rows[index],a=$('arm').value,base=index&~31
 $('panel').value=base/32
 choices('order',[0,1].map(j=>[j,names(rows[base+j*16]).join(' / ')]))
 choices('assignment',[0,1].map(j=>[j,rows[base+j*2].visits[0].replace(' visited ',' → ').slice(0,-1)]))
 choices('display',rows[base].visits.map((s,j)=>[j,s.split(' ')[0]]))
 axes.forEach((k,j)=>$(k).selectedIndex=(index>>(4-j))&1)
 $('counter').textContent='Request '+(index+1)+' · '+(match.indexOf(index)+1)+' of '+num(match.length)+' matching requests'
 $('back').disabled=$('next').disabled=match.length<2
 $('event').textContent=r.event
 $('truth').textContent='Expected owner · '+r.person+'     /     Expected city · '+r.gold
 $('chats').innerHTML=chat(r,'Text')+chat(r,a)
 $('contrast').textContent=['first','pred'].map((k,j)=>(j?'City':'Owner')+
   (r.answers.Text[k]===r.answers[a][k]?' matches Text':' differs from Text')).join(' · ')
 $('comparePilot').hidden=!r.single
 if(r.single){
  $('pilotLabel').textContent='Pilot '+(index+1)+' · '+r.event+' Expected '+r.person+' → '+r.gold
  chat(r,'Text',true)
 }
}
let filters
function jump(){
 match=filters[$('filter').value]
 if(!match.includes(index))index=match[0]
 draw()
}
function compare(){
 const a=$('arm').value
 const list=fn=>rows.map((r,i)=>fn(r,i)?i:-1).filter(i=>i>=0)
 const full=k=>rows.filter((r,i)=>i%32===0).map((r,j)=>rows.slice(32*j,32*j+32).every(v=>hit(v,k)))
 const baseline=full('Text'),other=full(a)
 filters={'All requests':list(()=>true),'City differs':list(r=>r.answers[a].pred!==r.answers.Text.pred),
  'Owner differs':list(r=>r.answers[a].first!==r.answers.Text.first),
  'Text alone gets city':list(r=>hit(r,'Text')&&!hit(r,a)),
  'Comparison alone gets city':list(r=>!hit(r,'Text')&&hit(r,a)),
  'Requests in gained panels':list((r,i)=>other[i>>5]&&!baseline[i>>5]),
  'Requests in lost panels':list((r,i)=>baseline[i>>5]&&!other[i>>5]),
  'Tied owner reply':list(r=>r.answers.Text.first===null||r.answers[a].first===null),
  'Right owner, wrong city':list(r=>r.answers[a].first===r.person&&!hit(r,a))}
 choices('filter',Object.entries(filters).filter(([k,v])=>v.length).map(([k,v])=>[k,k+' · '+num(v.length)]))
 jump()
}
function refresh(){
 const s=data[$('split').value]
 rows=s.rows
 stats=s.stats
 arms=methods.filter(a=>stats[a])
 choices('arm',arms.slice(1).map(a=>[a,labels[a]]))
 choices('panel',rows.filter((r,i)=>!(i%32)).map((r,i)=>[i,(i+1)+' · '+names(r).join(' / ')]))
 table('disagreement','Comparison with Text',['vs Text','Owner differs','City differs','Cities gained','Cities lost','Actor pairs /'+num(rows.length/2)],
  arms.slice(1).map(a=>[a,...['first','pred'].map(k=>sum(rows,r=>r.answers[a][k]!==r.answers.Text[k])),
    sum(rows,r=>hit(r,a)&&!hit(r,'Text')),sum(rows,r=>hit(r,'Text')&&!hit(r,a)),stats[a].reversal_pairs]))
 index=0
 parts()
 compare()
}
$('split').onchange=refresh
$('arm').onchange=compare
$('condition').onchange=parts
$('filter').onchange=jump
for(const id of ['panel',...axes])$(id).onchange=()=>{
 index=axes.reduce((n,k)=>n*2+$(k).selectedIndex,Number($('panel').value))
 if(!match.includes(index))$('filter').selectedIndex=0
 jump()
}
for(const id of ['next','back'])$(id).onclick=()=>{
 index=match[(match.indexOf(index)+(id==='next'?1:-1)+match.length)%match.length]
 draw()
}
$('seePilot').onclick=()=>{
 $('split').value='pilot'
 refresh()
 index=rows.findIndex(r=>hit(r,'Text')&&r.pronoun!==r.gold&&r.direct!==r.gold)
 draw()
 $('comparePilot').scrollIntoView()
}
overview()
pilotSummary()
choices('split',data.test?[['test','Main · 4,096'],['pilot','Pilot · 512']]:[['pilot','Pilot · 512']])
refresh()
if(main&&filters['City differs'].length){$('filter').value='City differs';jump()}
</script></html>"""


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: python page.py PRIOR PREV OUT")
    prior, prev, out = map(Path, sys.argv[1:])
    raw = json.dumps(payload(prior, prev, out), separators=(",",":"), allow_nan=False)
    (out/"index.html").write_text(HTML.replace("PAYLOAD", raw.replace("<", r"\u003c")), encoding="utf-8")
