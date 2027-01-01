"""Build one offline F603 evidence browser from journal, scores and query traces."""
import json
from pathlib import Path
import sys


def build(out, page):
    run = out / "run"
    log = [json.loads(line) for line in (run / "journal.jsonl").read_text().splitlines()]
    rows = [json.loads(line) for line in (run / "rows.jsonl").read_text().splitlines()]
    scores = json.loads((run / "scores.json").read_text())
    timing = run / "timing.json"
    if [e[1] for e in log] != list(range(1, len(log) + 1)):
        raise ValueError("non-contiguous journal")
    for row in rows:
        facts = log[row["base"]:row["at"] + 4]
        if len(facts) != 16 or any(f[2][0] != row["activity"] for f in facts):
            raise ValueError("expected 12 observations and 4 challenge reports per activity")
        for event, fact in zip(row["events"], facts[:12], strict=True):
            if event["text"] != fact[4] or event["stamp"] != fact[1]:
                raise ValueError("trace and journal disagree")
        # Keep source text and predicted fields from the persisted journal.
        row["facts"] = [f[1:5] for f in facts]
        del row["events"]
        for q in row["questions"]:
            q["answers"] = {k: a["answer"] for k, a in q["arms"].items()}
            q["record"] = q.pop("arms")["record"]
        row["probes"] = {k: v["record"] for k, v in row["probes"].items()}
    payload = dict(rows=rows, scores=scores, size=(run / "journal.jsonl").stat().st_size,
                   cost=json.loads(timing.read_text())["cost"] if timing.is_file() else None)
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(HTML.replace("__DATA__", data), encoding="utf-8")
    print(page, page.stat().st_size, "bytes,", len(rows), "histories")


HTML = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Two handovers · F603</title>
<style>
:root{--ink:#152e3b;--muted:#546772;--green:#006856;--wash:#e0f4ed;--line:#d2dcda;--rust:#a43619;--cream:#fff0e6}
*{box-sizing:border-box}body{margin:0;background:#f4f5f1;color:var(--ink);font:15px/1.45 system-ui,sans-serif}
main{width:min(1140px,95%);margin:auto;padding:30px 0 46px}h1,h2,p{margin:0}
h1{font:clamp(31px,4vw,48px)/1.1 Georgia,serif;letter-spacing:-.03em;margin:6px 0 12px}
h2{font-size:19px;line-height:1.3}p{max-width:82ch}small,summary,.sub{color:var(--muted);font-size:13px}
.k,label{color:var(--green);font:700 12px/1.4 ui-monospace,monospace;letter-spacing:.055em;text-transform:uppercase}
section{padding:18px;border:1px solid var(--line);border-radius:14px;background:white;margin-top:16px}
.controls{display:flex;gap:10px;align-items:end;flex-wrap:wrap}
label{display:grid;grid-template-columns:minmax(0,1fr);gap:5px;flex:auto;min-width:0}
button,select{color:var(--ink);padding:8px 10px;font:600 14px system-ui;min-height:41px;max-width:100%;border:1px solid #adbfbc;
border-radius:7px;background:#fff;cursor:pointer;text-transform:none;letter-spacing:0}
button:hover,select:hover{background:#f2f9f7}button:disabled{opacity:.55;cursor:default}
button.primary{background:var(--ink);color:white}button.primary:hover{background:var(--green)}
:focus-visible{outline:3px solid #d9792e;outline-offset:3px}
#question{font:clamp(23px,3vw,31px)/1.24 Georgia,serif;margin:12px 0}
.split{display:grid;gap:16px;grid-template-columns:1fr 1fr}.split>*{min-width:0}
.flex{display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px;align-items:center}
.answers{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:14px 0}
.answer{background:#f1f4f5;border-radius:9px;padding:10px 13px;overflow-wrap:anywhere}
.answer b{display:block;font-size:19px}.good{color:var(--green);background:var(--wash)}.bad{color:var(--rust);background:var(--cream)}
summary{cursor:pointer;font-weight:650;padding:5px 0}details[open] summary{margin-bottom:5px}
ol{padding:0;list-style:none;margin:12px 0 8px}li{display:flex;align-items:center;gap:10px;padding:8px 10px;border-radius:8px}
li+li{margin-top:3px}li small{display:block}.event{border-bottom:1px solid #edf1ef}
.num{font:13px ui-monospace,monospace;min-width:45px;color:var(--muted)}
.badge{border-radius:50%;color:#fff;background:var(--green);font-size:13px;font-weight:bold;display:inline-grid;place-items:center;flex:0 0 24px;height:24px}
.event .badge{margin-left:auto}.used{background:var(--wash)}.used small{color:var(--green)}
.read{background:#f3f6f6;padding:13px 10px;align-items:flex-start}.read p{font-size:16px;margin:3px 0}
.read+li{margin-top:8px}.status{font-size:13px;font-weight:700;padding:4px 8px;border-radius:5px}
hr{border:0;border-top:1px solid var(--line);margin:15px 0}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;margin:8px 0}
td,th{text-align:right;padding:7px 3px;border-bottom:1px solid var(--line)}
td:first-child,th:first-child{text-align:left}th{font-size:13px;color:var(--muted)}
#cost{margin-top:10px}#result{overflow-wrap:anywhere}#controls{margin-top:20px}#challenge{margin-top:8px}#challenge>div{display:flex;flex-wrap:wrap;gap:6px}
footer{padding:12px 4px 0}#next,#direct{font-size:13px}
@media(max-width:800px){.split{grid-template-columns:1fr;gap:0}section{padding:13px}main{padding-top:17px}}
@media(max-width:540px){button,select{min-height:44px}label{width:100%}#challenge>div{width:100%}#next,#direct{flex:1;padding:6px}.answer{padding:7px}
.answer b{font-size:16px}.answers{gap:5px}small{font-size:12px}td,th{font-size:12px}.num{min-width:38px;font-size:12px}li{gap:6px;padding:7px 5px}}
</style>
<main>
<header><div class="k">F603 &nbsp; / &nbsp; Continuous memory &nbsp; / &nbsp; Offline replay</div>
<h1>Who had it first?</h1>
<p>Two boxes change hands twice. Their contents are revealed later. Follow a lookup back through time, then swap the first owners and check what changes.</p>
</header>
<section id="controls">
<div class="controls">
<label>History<select id="day"></select></label>
<label>Test<select id="kind"><option value="main">Main questions</option><option value="missing">Missing report</option>
<option value="duplicate">Same report twice</option><option value="conflicting">Conflicting reports</option></select></label>
<label id="pick">Question<select id="query"></select></label>
<button class="primary" id="swap">Swap first owners</button><button id="verbs">Change verbs</button></div>
<div class="flex" id="challenge"><small id="pair"></small><div>
<button id="next">Next memory error</button> <button id="direct">Next English error</button></div></div>
</section>
<div id="result" aria-live="polite">
<section>
<div class="flex"><span id="cut" class="k"></span><span id="verdict" class="status"></span></div>
<h2 id="question"></h2><div id="answers" class="answers"></div><p id="note"></p>
</section>
<div class="split">
<section><div class="flex"><h2>Retrieval order</h2><small id="charge"></small></div>
<ol id="reads"></ol><p class="sub" id="expected"></p><hr>
<details open id="controlsInfo"><summary>Other controls</summary><div id="others"></div></details>
<details><summary>Which information was supplied?</summary>
<p class="sub">The program receives the activity, round, box, object associations, city updates and question type. Qwen2.5-3B-Instruct predicts the two owners from each transfer sentence alone. The program chooses which links to follow. For a city it uses the predicted first owner as the lookup key. The English reader sees the whole relevant activity on each question.</p></details>
</section>
<section><div class="flex"><h2>Journal order</h2><small id="range"></small></div>
<small>Numbers in circles show retrieval order. Arrows show predicted giver → recipient.</small>
<ol id="events"></ol></section></div>
</div>
<section><h2>Across all histories</h2>
<p class="sub">A complete pair requires all 16 answers across both versions. Indexed answers must also cite the right events. English is scored by answer alone.</p>
<table><thead><tr><th>Verbs</th><th>Memory</th><th>English</th><th>Parser</th></tr></thead><tbody id="summary"></tbody></table>
<div id="extras"></div><p id="cost" class="sub"></p>
</section>
<footer class="sub">Frozen Qwen2.5-3B-Instruct · Two calls per transfer or one per English question · All data embedded locally</footer>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
'use strict';
const $ = id=>document.getElementById(id);
const {rows,scores,cost,size}=JSON.parse($('data').textContent);
const escape = x=>String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const fmt = n=>n.toLocaleString('en-US');
const value = x=>x===null?'Declined':x===''?'Tie':x;
const named = {original:'gave / received',novel:'handed / took'};
const descriptions = {initial:'Original owner',middle:'Middle owner',current:'Current owner',city:'Original owner’s city'};
const stamps = t=>t.map(i=>'#'+i).join(' → ') || 'No entry';
const same = (a,b)=>JSON.stringify(a)===JSON.stringify(b);
const match = q=>q.record.answer===q.gold && same(q.record.trace.flatMap(t=>t.stamps),q.path);
const display = (name,result,ok)=>'<div class="answer '+(ok===undefined?'':ok?'good':'bad')+'"><small>'+escape(name)+'</small><b>'+escape(value(result))+'</b></div>';
const options = (id,list,idx)=>{$(id).replaceChildren(...list.map((s,i)=>new Option(s,i))); $(id).selectedIndex=idx};
const ask = (kind,item)=>({
 initial:'Who had the '+item+' before the first transfer?',
 middle:'Who held the '+item+' between transfers?',
 current:'Who has the '+item+' after both transfers?',
 city:'Where is the original owner of the '+item+' now?'
})[kind];
function select(i,kind,j){
 const row=rows[i], main=kind==='main', missing=kind==='missing', previously=kind==='duplicate';
 $('day').selectedIndex=i; $('kind').value=kind;
 const candidates=main?row.questions:row.probes[kind];
 const labels=candidates.map(q=>main?q.item+' · '+descriptions[q.ask]:missing?q.trace[0].key[2]+' box':q.trace[0].key[2]);
 options('query',labels,j);
 const q=candidates[j], a=main?q.record:q, path=a.trace.flatMap(t=>t.stamps), at=a.trace[0].at;
 const gold=main?q.gold:missing?'Missing':previously?row.questions[j*4].gold:'Conflict';
 const ok=main?match(q):previously?a.answer===gold:a.status===(missing?'missing-transfer':'conflict-transfer');
 const item=main?q.item:a.trace[0].key[2];
 $('pair').textContent='Pair '+(row.pair+1)+' · '+(row.variant?'B':'A')+' · '+named[row.family];
 $('cut').textContent=row.activity+'  /  As of #'+at;
 $('verdict').textContent=ok?(main?'Answer and evidence match':'Expected response'):main&&a.answer===gold?'Wrong evidence':'Mismatch';
 $('verdict').className='status '+(ok?'good':'bad');
 $('question').textContent=missing?'Who holds the '+item+' box after round two?':ask(main?q.ask:'initial',item);
 const reply=a.answer===null?(a.status==='missing-transfer'?'Missing':a.status==='conflict-transfer'?'Conflict':'Declined'):a.answer;
 $('answers').innerHTML=display('Memory',reply,ok)+display('Expected',gold)+
   (main?display('Full English',q.english,q.english===gold):display('Response',a.answer===null?'Declined':'Answered'));
 $('note').textContent=main?({
  city:'The first transfer points to a person. The most recent visit for that person supplies the city.',
  current:'The second transfer supplies its recipient. The first transfer is unnecessary here.',
  middle:'The first recipient and the next giver must agree. A mismatch triggers a request for evidence.',
  initial:'Only the first transfer identifies the original owner. Swap owners to test the same ending.'
 })[q.ask]:missing?'The second round has yet to happen. This early question names the box directly.':
   previously?'A repeated report with identical roles should preserve the original answer.':
   'A later report disagrees about the same transfer. The archive should flag the conflict.';
 $('charge').textContent=a.trace.length+' reads · '+a.trace.reduce((sum,t)=>sum+t.visits,0)+' nodes visited';
 $('reads').innerHTML=a.trace.map((t,k)=>{
   const [,type,key,step]=t.key;
   const title=type==='transfer'?'Round '+step+' · '+key+' box':type==='contains'?'Contents · '+key:'Latest visit · '+key;
   const val=t.status!=='ok'?t.status:type==='contains'?t.value[0]+' box':t.value.map(value).join(' → ');
   return '<li class="read"><span class="badge">'+(k+1)+'</span><div><b>'+escape(title)+'</b><p>'+escape(val)+
       '</p><small>'+escape(stamps(t.stamps))+' · '+t.visits+' nodes</small></div></li>';
 }).join('');
 $('expected').textContent=main?'Expected path  '+stamps(q.path)+(a.status==='ok'?'':' · '+a.status):'Archive response  '+a.status;
 $('controlsInfo').hidden=!main;
 if(main){
   const controls=[['Template parser',q.answers.grammar],['Subject first',q.answers.position],['Memory off',q.answers.off],['Stale visit',q.answers.stale],['Supplied addresses',q.supplied]];
   $('others').innerHTML='<table><tbody>'+controls.map(([k,v])=>'<tr><td>'+k+'</td><td>'+escape(value(v))+'</td></tr>').join('')+
    '</tbody></table><p class="sub">Supplied addresses select the reference records, keeping the predicted roles. For a city this bypasses the predicted name. The stale control changes only city reads.</p>';
 }
 const events=row.facts.filter(f=>f[0]<=at);
 $('range').textContent='#'+events[0][0]+' – #'+at;
 $('events').innerHTML=events.map(([stamp,key,fields,text])=>{
   const idx=a.trace.findIndex(t=>t.stamps.includes(stamp));
   const info=key[1]==='transfer'?'<small>Round '+escape(key[3])+' · '+escape(fields.map(value).join(' → '))+'</small>':'';
   return '<li class="event'+(idx>=0?' used':'')+'"><span class="num">#'+stamp+'</span><div>'+escape(text)+info+
      '</div>'+(idx<0?'':'<span class="badge">'+(idx+1)+'</span>')+'</li>';
 }).join('');
 location.replace('#'+[i,kind,j].join('/'));
}
const day=()=>$('day').selectedIndex, kind=()=>$('kind').value, query=()=>$('query').selectedIndex;
options('day',rows.map(r=>r.activity+' · '+(r.pair+1)+(r.variant?'B':'A')),0);
$('day').onchange=()=>select(day(),kind(),query());
$('kind').onchange=()=>select(day(),kind(),0);
$('query').onchange=()=>select(day(),kind(),query());
for(const [control,field] of [['swap','variant'],['verbs','family']]){
 $(control).onclick=()=>{
   const r=rows[day()], other=field==='variant'?'family':'variant';
   const i=rows.findIndex(s=>s.pair===r.pair&&s[other]===r[other]&&s[field]!==r[field]);
   select(i,kind(),query());
 };
}
for(const [control,predicate] of [['next',q=>!match(q)],['direct',q=>q.english!==q.gold]]){
 const hits=rows.flatMap((r,i)=>r.questions.flatMap((q,j)=>predicate(q)?[8*i+j]:[]));
 $(control).disabled=!hits.length;
 $(control).textContent+=' ('+hits.length+')';
 $(control).onclick=()=>{
   const pick=hits.find(n=>n>8*day()+(kind()==='main'?query():-1))??hits[0];
   select(Math.floor(pick/8),'main',pick%8);
 };
}
$('summary').innerHTML=Object.entries(scores).map(([k,s])=>'<tr><td>'+escape(named[k])+'</td>'+
 ['record','english','grammar'].map(a=>'<td>'+s.by_arm[a].complete+' / '+s.pairs+'</td>').join('')+'</tr>').join('');
$('extras').innerHTML=Object.entries(scores).map(([k,s])=>'<p class="sub"><b>'+escape(named[k])+'</b> · '+
   s.by_arm.record.strict+'/'+s.n+' memory questions · '+s.probes.missing+'/'+s.probe_n+' missing · '+
   s.probes.duplicate+'/'+s.probe_n+' repeated · '+s.probes.conflicting+'/'+s.probe_n+' conflicting</p>').join('');
$('cost').textContent=fmt(size)+' journal bytes including challenge records.'+(cost?' Main run used '+fmt(cost.record.calls)+
 ' writing calls ('+fmt(cost.record.positions)+' input positions) and '+fmt(cost.english.calls)+
 ' full English calls ('+fmt(cost.english.positions)+' input positions). Auxiliary probes reused cached answers.':'');
let [i,k,j]=location.hash.slice(1).split('/');
if(!/^\d+$/.test(i)||!rows[+i]||!['main','missing','duplicate','conflicting'].includes(k)||!/^\d+$/.test(j)||+j>=(k==='main'?8:2)){
 i=0;k='main';j=3;
}
select(+i,k,+j);
</script></html>"""


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
