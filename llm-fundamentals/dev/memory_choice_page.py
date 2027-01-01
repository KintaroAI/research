"""F604 offline browser of observed choices, evidence, and counterfactuals."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from continuous import Hit
from memory_choice_scores import metrics
from memory_policy import caption, describe, LETTERS


def evidence(case, name):
    result = []
    for hit in case[name]:
        if any(s > case["at"] for s in hit["stamps"]) or hit["at"] != case["at"]:
            raise ValueError("incorrect cutoff")
        result.append([caption(Hit(**hit)), hit["stamps"], hit["visits"]])
    return result


def build(out, page):
    run = out / "run"
    cells = json.loads((run/"scores.json").read_text())["cells"]
    groups, counts, rows = {}, defaultdict(Counter), []
    with (run/"rows.jsonl").open() as src:
        for line in src:
            row = json.loads(line)
            m = metrics(row)
            key = row["kind"]
            counts[key].update(m)
            items = groups.setdefault(row["activity"], {}).setdefault(row["item"], {})
            if key in items:
                raise ValueError("duplicate question")
            items[key] = len(rows)
            record = {k:row[k] for k in ("activity","item","at","kind","family","pair","gold","question")}
            for name in ("selected","supplied","off"):
                record[name] = row[name]["answer"]
            if "scripted" in row:
                record["scripted"] = row["scripted"]
            record["trace"] = evidence(row,"trace")
            record["oracle"] = evidence(row,"oracle")
            record["choices"] = [[list(map(describe,c["options"])), c["scores"], c["raw"], c["letter"]]
                                 for c in row["choices"]]
            record["m"] = {k:m[k] for k in ("sufficient","exact","strict","invalid","positions","early","constrained")}
            rows.append(record)
    for key,c in counts.items():
        if cells[key] != c:
            raise ValueError(f"score mismatch in {key}")
    for day in groups.values():
        for cases in day.values():
            for left,right in (("initial","conflict"),("current","missing")):
                a,b = (rows[cases[k]] for k in (left,right))
                if a["question"] != b["question"] or a["choices"][0][0] != b["choices"][0][0]:
                    raise ValueError("matched cases must present the same initial choices")
    data = json.dumps(dict(rows=rows,groups=groups,cells=cells,letters=LETTERS),
                      separators=(",",":"),allow_nan=False).replace("<", r"\u003c")
    page.parent.mkdir(parents=True,exist_ok=True)
    page.write_text(HTML.replace("__DATA__",data),encoding="utf-8")
    print(page, page.stat().st_size, "bytes,",len(rows),"questions")


HTML = r"""<!DOCTYPE html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Choosing memories · F604</title>
<style>
:root{--ink:#152e3b;--green:#006856;--muted:#546772;--rule:#d2dcda}
*{box-sizing:border-box}body{margin:0;background:#f4f5f1;color:var(--ink);font:15px/1.48 system-ui,sans-serif}
main{width:min(1140px,95%);margin:auto;padding:28px 0 42px}h1,h2,h3,p{margin:0}
h1,#question{font:clamp(32px,4vw,48px)/1.15 Georgia,serif;letter-spacing:-.03em;margin:7px 0 12px}
h2{font-size:19px}#question{font-size:clamp(24px,3vw,31px)}h3{font-size:15px}
p{max-width:84ch}small,.sub,summary{font-size:13px;color:var(--muted)}
.k,label{color:var(--green);font:700 12px/1.45 ui-monospace,monospace;text-transform:uppercase;letter-spacing:.04em}
section{background:white;border:1px solid var(--rule);border-radius:14px;margin-top:15px;padding:18px;min-width:0}
.flex{display:flex;gap:9px;align-items:center;flex-wrap:wrap}.between{justify-content:space-between}
label{display:grid;flex:1;gap:4px;min-width:125px}
select,button{color:var(--ink);background:#fff;border:1px solid #adbfbc;border-radius:7px;min-height:40px;
font:600 14px system-ui;padding:7px 11px;max-width:100%;cursor:pointer}
select:hover,button:hover{background:#ecf7f2}button:disabled{opacity:.5;cursor:default}
:focus-visible{outline:3px solid #d9792e;outline-offset:3px}#match{color:white;background:var(--ink)}
#jumps{margin-top:10px}#jumps button{font-size:13px;padding:5px 9px}
#answers,.panes{display:grid;gap:9px;grid-template-columns:repeat(5,1fr)}
.panes{grid-template-columns:1.12fr 1fr;gap:15px}#answers{margin:13px 0}
#answers div,.hit{padding:9px 12px;border-radius:9px;background:#f1f4f5;overflow-wrap:anywhere}
#answers b{display:block;font-size:19px}.hit{margin:11px 0}.hit small{display:block;margin-bottom:2px}
.good{background:#e0f4ed!important;color:var(--green)}.bad{background:#fff0e6!important;color:#a43619}
#status{font-size:13px;font-weight:bold;padding:4px 8px;border-radius:5px}
.decision{border-left:2px solid var(--rule);padding-left:14px;margin:8px 0 8px 12px}
table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;margin:7px 0}
th,td{padding:6px;border-bottom:1px solid #e3ebe8;text-align:right}
th:first-child,td:first-child{text-align:left}tr.good{font-weight:600}
summary{cursor:pointer;font-weight:650}details{margin-top:14px}
footer{margin:15px 4px}.scroll{overflow:auto}.note{margin:10px 0}code{white-space:pre-wrap;overflow-wrap:anywhere}
@media(max-width:800px){.panes{grid-template-columns:1fr;gap:0}#answers{grid-template-columns:repeat(3,1fr)}}
@media(max-width:550px){section{padding:13px}label{min-width:44%}#match{width:100%}#answers{grid-template-columns:1fr 1fr}
#jumps button{flex:1;min-width:46%}td,th{padding:5px 3px;font-size:13px}.decision{margin-left:6px;padding-left:8px}}
</style>
<main>
<div class="k">F604 &nbsp; / &nbsp; Continuous memory &nbsp; / &nbsp; Offline replay</div>
<h1>Which record should I open?</h1>
<p>The first lookup tells Qwen which box holds the item. It can then request up to two more records.
Follow each choice and check whether a different set of evidence would help.</p>
<section>
<div class="flex" style="align-items:end">
<label>Activity<select id="day"></select></label>
<label>Item<select id="item"></select></label>
<label>Question<select id="kind"></select></label>
<button id="match">Compare</button></div>
<div class="flex" id="jumps"></div>
</section>
<section aria-live="polite">
<div class="flex between"><div id="cut" class="k"></div><div id="status"></div></div>
<h2 id="question"></h2>
<div id="answers"></div><p id="explain"></p>
</section>
<div class="panes"><section>
<div class="flex between"><h2>Reader’s path</h2><small id="cost"></small></div>
<div id="path"></div>
<details><summary>How to read the scores</summary>
<p class="sub">Each option gets the logit of its letter. Bigger scores win. The raw token comes from the full vocabulary.
If two menu letters tie for first, the route is invalid. Only the summary sentences are shown to the reader.
Times, comparisons and expected answers are shown here for inspection.</p></details>
</section>
<section><h2>With the required records</h2>
<p class="sub">The evaluator supplies the reference addresses. A city lookup then skips the need to infer whose visit to read.</p>
<div id="oracle"></div><p id="why" class="note"></p>
<h3>Matched questions</h3><div id="twins"></div>
<details><summary>What stays fixed?</summary>
<p class="sub">Each activity has two boxes, two handovers per box and changing city records.
The reader receives an activity, an item, a time limit and one question.
It starts from the saved contents, then chooses among operations offered by the program.
With memory off, Qwen sees only the answer instructions and question. The F603 program uses fixed requests and a fixed readout on valid cases.</p></details>
</section></div>
<section><h2>Across the stream</h2>
<p class="sub">Counts per question type. Strict success requires all necessary records, a valid route and the correct answer.
A correct Unknown also needs the missing or contradictory record to have been requested.</p>
<div class="scroll"><table><thead><tr><th>Question</th><th>Cases</th><th>Evidence found</th><th>Right answer</th>
<th>Strict</th><th>Supplied</th><th>Memory off</th></tr></thead><tbody id="summary"></tbody></table></div>
<p id="totals" class="sub"></p>
</section>
<footer class="sub">Frozen Qwen2.5-3B-Instruct · Saved summaries from F603 · Every view runs offline</footer>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
'use strict';
const $=id=>document.getElementById(id),{groups,rows,cells,letters}=JSON.parse($('data').textContent);
const label={initial:'Original owner',middle:'Middle owner',current:'Final owner',city:'Original owner’s city',missing:'Missing round',conflict:'Conflicting reports'};
const twin={initial:'conflict',conflict:'initial',current:'missing',missing:'current'};
const esc=x=>String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const val=x=>x===null?'Declined':x===''?'Tie':x;
const token=x=>x===''?'Tie':esc(JSON.stringify(x));
const badge=(title,v,ok)=>'<div class="'+(ok===undefined?'':ok?'good':'bad')+'"><small>'+esc(title)+'</small><b>'+esc(val(v))+'</b></div>';
const options=(id,entries)=>$(id).replaceChildren(...entries.map(([key,text])=>new Option(text,key)));
function hit([text,stamps,visits],i){
 const ids=stamps.length?stamps.map(s=>'#'+s).join(' and '):'No record';
 return '<div class="hit"><small>Read '+(i+1)+' · '+ids+' · '+visits+' nodes</small>'+esc(text)+'</div>';
}
function menu([ops,scores,raw,letter],j){
 const options=ops.map((s,i)=>'<tr class="'+(letter===letters[i]?'good':!letter&&scores[i]===Math.max(...scores)?'bad':'')+'"><td>'+letters[i]+' · '+esc(s)+'</td><td>'+scores[i]+'</td></tr>').join('');
 return '<div class="decision"><div class="flex between"><h3>Choice '+(j+1)+'</h3><small>Raw token <code>'+token(raw)+
 '</code> · Menu <b>'+esc(val(letter))+'</b></small></div><table><thead><tr><th>Operation</th><th>Logit</th></tr></thead><tbody>'+
 options+'</tbody></table>'+(letter===''?'<small class="bad">Invalid choice after a tie</small>':raw!==letter?'<small>Restricting the output changed the choice.</small>':'')+'</div>';
}
let selected;
function select(i,link=true){
 const r=rows[i],m=r.m,items=groups[r.activity],cases=items[r.item],other=cases[twin[r.kind]];
 selected=i;
 $('day').value=r.activity;
 options('item',Object.keys(items).map(x=>[x,x])); $('item').value=r.item;
 $('kind').value=r.kind;
 $('match').textContent=other===undefined?'No matched change':({initial:'Add conflicting report',current:'Hide round two'})[r.kind]||'Restore clean evidence';
 $('match').disabled=other===undefined; $('match').onclick=()=>select(other);
 $('cut').textContent=r.activity+' / through #'+r.at+' / pair '+(r.pair+1)+' / '+(r.family==='original'?'gave, received':'handed, took');
 $('question').textContent=r.question;
 $('status').className=m.strict?'good':'bad';
 $('status').textContent=m.strict?'Answer and evidence match':m.invalid?'Menu tie':!m.sufficient?'Missing required read':'Wrong answer after retrieval';
 $('answers').innerHTML=badge('Reader',r.selected,r.selected===r.gold)+badge('Expected',r.gold)+badge('Supplied',r.supplied,r.supplied===r.gold)+
 badge('Memory off',r.off,r.off===r.gold)+(r.scripted===undefined?'':badge('F603 program',r.scripted,r.scripted===r.gold));
 $('explain').textContent=m.invalid?'A tied choice invalidated the route.':m.strict?(m.exact?'All required records were retrieved within the minimum number of reads.':'The answer is supported. One extra lookup was used.'):
 !m.sufficient?(m.early?'The reader finished too soon. ':'The reader ran out of reads. ')+(r.gold===r.selected?'Its answer matched without the required evidence.':'A required record was missed.'):
 'The required addresses were reached. Inspect the stored fields and the final answer.';
 $('path').innerHTML=hit(r.trace[0],0)+r.choices.map((c,j)=>menu(c,j)+(r.trace[j+1]?hit(r.trace[j+1],j+1):'')).join('');
 $('oracle').innerHTML=r.oracle.map(hit).join('');
 $('cost').textContent=r.trace.length+' reads · '+(r.choices.length+1)+' calls · '+m.positions+' input positions';
 $('why').textContent=r.supplied===r.gold?(m.strict?'Both conditions passed.':'With the required records the reader gives the expected answer.'):
 'Even with reference addresses the final token is wrong or tied. A stored role may also be incorrect.';
 $('twins').innerHTML=other===undefined?'<p class="sub">Only original and final owners have matched challenges.</p>':
 '<p class="sub">Same item, question and opening menu. The missing case hides the second round. The conflict case includes a later disputed report.</p>'+
 '<table><thead><tr><th>Condition</th><th>Answer</th><th>Expected</th><th>Strict</th></tr></thead><tbody>'+
 [r,rows[other]].map(s=>'<tr><td>'+esc(label[s.kind])+'</td><td>'+esc(val(s.selected))+'</td><td>'+esc(s.gold)+'</td><td>'+(s.m.strict?'Yes':'No')+'</td></tr>').join('')+'</tbody></table>';
 if(link) location.replace('#'+i);
}
options('day',Object.keys(groups).map(a=>[a,a]));
options('kind',Object.entries(label));
$('day').onchange=()=>select(Object.values(groups[$('day').value])[0][$('kind').value]);
$('item').onchange=$('kind').onchange=()=>select(groups[$('day').value][$('item').value][$('kind').value]);
for(const [text,filter] of [['Next route miss',m=>!m.sufficient],['Next readout error',m=>m.sufficient&&!m.strict&&!m.invalid],
 ['Next menu change',m=>m.constrained],['Next strict success',m=>m.strict]]){
 const btn=document.createElement('button'),hits=rows.flatMap((r,i)=>filter(r.m)?[i]:[]);
 btn.disabled=!hits.length;btn.textContent=text+' ('+hits.length+')';btn.onclick=()=>select(hits.find(i=>i>selected)??hits[0]);$('jumps').append(btn);
}
$('summary').innerHTML=Object.entries(label).map(([k,name])=>'<tr><td>'+name+'</td>'+['n','sufficient','answer','strict','supplied','off']
 .map(key=>'<td>'+cells[k][key]+'</td>').join('')+'</tr>').join('');
$('totals').textContent=[['valid','Valid'],['adverse','Missing or conflicting']].map(([k,name])=>name+' · '+cells[k].strict+'/'+cells[k].n+' strict').join('     /     ');
const start=location.hash.slice(1);
const first=rows.findIndex(r=>r.kind==='city'&&r.m.strict);
select(/^\d+$/.test(start)&&rows[+start]?+start:first>=0?first:Math.max(0,rows.findIndex(r=>r.choices.length===2)));
</script></html>"""


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
