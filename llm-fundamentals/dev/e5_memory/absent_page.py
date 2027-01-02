"""F666 offline companion. Join frozen decisions to sentences without running a selector."""
import json
from pathlib import Path
import sys

import numpy as np

from .audit import load, require
from .cue_index import parse
from .cue_search import decode
from .graph_audit import digest
from .mixed_cases import grammar

ARMS = ("E5", "Confirm", "StrictRole", "Rule4")


def check_files(folder, expected):
    require(digest(folder/"audit.json")==expected, "archive pin")
    evidence = load(folder/"audit.json")
    require(all(digest(folder/f)==h for f,h in evidence["files"].items()),"archive changed")


def collect(mixed,cues,out):
    audit = load(out/"audit.json")
    check_files(mixed,audit["mixed_sha256"])
    check_files(cues,audit["cues_sha256"])
    require(audit["pairs"]==8192 and all(digest(out/f)==h for f,h in audit["files"].items()),
            "F666 evidence")
    raw = load(cues/"archive.json")
    original = load(cues/"ranks.json")["rankings"]
    decisions = load(out/"ranks.json")["choices"]
    inputs = load(out/"inputs.json")
    rows = load(mixed/"test.json")["rows"]
    events = load(mixed/"events.json")
    owners = list(map(grammar,events))
    guesses = [[rows[2*i+r]["pred"]["Aligned"] for r in (0,1)] for i in range(len(events))]
    questions = [[s,*parse(s)] for s in raw["questions"]]
    # The F666 selector saw only four positions. Restore the removed sentence and
    # promoted fifth candidate from the pinned source ordering for display only.
    x = np.load(mixed/"x.npy",allow_pickle=False).astype(float)
    q = np.load(cues/"queries.npy",allow_pickle=False).astype(float)
    pairs = []
    for p,pool in enumerate(raw["pools"]):
        order = np.argsort(-np.einsum("qd,nd->qn",q,x[pool]),axis=1,kind="stable")
        require(order[:,:4].tolist()==original["E5"][p],(p,"original E5 order"))
        for j,(_,name,color,role) in enumerate(questions):
            target = pool[original["Text"][p][j][0]]
            ids = [pool[i] for i in order[j]]
            other = next(t for t in reversed(ids) if set(owners[t]).isdisjoint(owners[target]))
            both = []
            for state,removed in enumerate((other,target)):
                index = 2*len(pairs)+state
                top = [t for t in ids if t!=removed][:4]
                rule = inputs[index][3]
                require(inputs[index]==[name,[guesses[t][1-role] for t in top],
                        [guesses[t][role] for t in top],
                        [pool.index(t) in original["Aligned"][p][j] for t in top],
                        [t==target for t in top]], (p,j,state,"candidate alignment"))
                mask = sum(1<<i for i,b in enumerate(rule) if b)
                chosen = [decisions[a][index] for a in ARMS]
                both.append([top,chosen,mask])
            pairs.append([target,other,*both])
    require(len(pairs)==audit["pairs"],"pair coverage")
    texts = decode(mixed)["Aligned"]
    changes = {i:t for i,t in enumerate(texts) if t!=events[i]}
    return dict(names=ARMS,stats=[audit["scores"][a] for a in ARMS],changes=changes,
                events=events,owners=owners,guesses=guesses,questions=questions,pairs=pairs)


def run(mixed,cues,out,destination):
    payload = json.dumps(collect(mixed,cues,out),separators=(",",":"),allow_nan=False)
    destination.write_text(HTML.replace("__ARCHIVE__",payload.replace("<","\\u003c")),encoding="utf-8")
    print("F666 offline browser",destination,destination.stat().st_size,"bytes")


HTML = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>F666 · When the answer disappears</title>
<style>
* {box-sizing:border-box}
:root {--paper:#f4f3ed;--teal:#09655e;--ink:#182d31;--line:#dbdfd9;--muted:#506362;--sand:#fff1de;--mist:#e1f3eb;--amber:#914106}
body {margin:0;background:var(--paper);color:var(--ink);font:16px/1.45 system-ui,sans-serif}
main {max-width:1140px;margin:auto;padding:28px 24px 40px}
h1,h2,h3,p {margin:0}
h1,h2 {font:normal clamp(2rem,4vw,3.2rem)/1.15 Georgia,serif;letter-spacing:-.025em}
h2 {font-size:clamp(1.6rem,3vw,2.2rem)}
h3 {font-size:1.1rem}
small,.small,footer {font-size:.84rem;color:var(--muted)}
.lead {max-width:80ch;color:#435857;margin:10px 0 20px}
.over {font-size:.76rem;letter-spacing:.14em;text-transform:uppercase;font-weight:bold;color:var(--teal);margin-bottom:6px}
.box,article {background:#fff;border:1px solid var(--line);border-radius:14px;overflow:hidden}
table {border-collapse:collapse;width:100%;font-size:.91rem;font-variant-numeric:tabular-nums}
th,td {text-align:left;vertical-align:middle;padding:8px 12px;border-bottom:1px solid var(--line)}
tbody tr:last-child>* {border-bottom:0}
thead th {color:#465b5c;background:#f7f9f6;font-size:.8rem;font-weight:600}
#results th {width:20%}
#results td {width:26.66%}
#results .bar {height:4px;border-radius:3px;background:#e6ebe8;margin-top:5px}
.bar i {background:#557e83;display:block;border-radius:3px;height:4px}
#results .focus {background:#eff9f5}
.focus .bar i {background:var(--teal)}
#results small {margin-left:6px}
.inline {display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
summary {cursor:pointer;color:var(--teal);font-size:.92rem;font-weight:600;padding:12px}
details {border-top:1px solid var(--line)}
details p,.explain {padding:0 12px 12px;color:#435857;font-size:.9rem}
nav {display:flex;gap:10px;align-items:flex-end;flex-wrap:wrap;margin:24px 0 16px}
label {font-size:.81rem;color:var(--muted);font-weight:600;display:block;flex:1}
nav label:first-child {flex:1.7}
input,select,button {display:block;min-width:0;border:1px solid #bcc8c4;background:white;color:var(--ink);height:40px;border-radius:8px;padding:5px 10px;font:500 .94rem system-ui,sans-serif}
select,input {margin-top:4px;width:100%}
button {cursor:pointer;color:#fff;background:var(--teal);border-color:var(--teal)}
button:hover {background:#064d47}
button:disabled {cursor:default;background:#5a7977}
:focus-visible {outline:3px solid #b95505;outline-offset:3px}
#pairbox {margin:10px 0 14px}
#pairbox p {margin-top:8px;color:var(--muted)}
#view {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
article {min-width:0}
article header {padding:16px;background:#e5efeb;border-top:4px solid var(--teal)}
article header p {font-size:.91rem;margin-top:6px}
article+article header {background:#f5ecdf;border-color:var(--amber)}
article td,article th {padding:8px}
article tbody th {font-size:.87rem}
.ok,.bad,.neutral {font-size:.8rem;font-weight:600;padding:3px 6px;border-radius:6px;display:inline-block}
.ok {color:var(--teal);background:var(--mist)}
.bad {color:var(--amber);background:var(--sand)}
.neutral {background:#e9edeb;color:#445752}
.cards {padding:12px}
.cards h3 {font-size:.93rem;margin-bottom:9px}
.item {padding:10px;border:1px solid var(--line);border-radius:9px;margin-top:8px;font-size:.92rem}
.item strong {font-size:.96rem}
.item b {font-size:.84rem;color:var(--teal);margin-right:5px}
.item p {margin:6px 0}
.item.target {background:#f2fbf6;border-color:#9bc6b8}
.item .small {display:flex;gap:6px 16px;flex-wrap:wrap}
.item .small strong {font-weight:600;font-size:.9rem;color:var(--ink)}
.item .inline {gap:6px;justify-content:flex-start}
#empty {margin-top:1rem}
#bottom {margin-top:14px;justify-content:center}
#bottom button:nth-child(2) {background:transparent;color:var(--teal)}
#status {scroll-margin-top:12px}
.cards summary {padding:0}
.stored {background:#f4f3ed;border-radius:6px;padding:6px 8px;white-space:pre-wrap}

footer {margin-top:20px;max-width:94ch}
#explain {margin:0 0 12px;color:var(--muted)}
@media(max-width:790px){
main {padding:18px 12px 32px}
#view {grid-template-columns:1fr}
nav label:first-child {flex-basis:100%}
nav label {min-width:95px}
th,td {font-size:.85rem;padding:7px}
#results small {display:block;margin-left:0}
thead th {font-size:.77rem}
}
@media(max-width:440px){
button {padding:5px 9px}
#results th {width:24%}
article td,article th {padding:7px 5px}
#results td,#results th {padding:7px 5px}
#failures td,#failures th {padding:6px 4px;font-size:.74rem}
}
</style>
<main>
<div class="over">F666 &nbsp; / &nbsp; Associative memory</div>
<h1>When the answer disappears</h1>
<p class="lead">Ask the same question twice. One 63-record archive contains the transfer. The other replaces it with an unrelated record. Can a reader find the right source and recognize when it’s gone?</p>
<section class="box" aria-label="Audited results">
<table id="results">
<thead><tr><th>Policy</th><th>Present<br>Grounded</th><th>Missing<br>Rejected</th><th>Both<br>Same cue</th></tr></thead><tbody></tbody>
</table>
<div class="explain">Each column covers 8,192 matched cues. A grounded answer needs the correct record and name. The test asks for at least 90% in each of the first two columns.</div>
<details><summary>How the policies work and which mistakes they make</summary>
<p>All four policies see the same shortlist in E5 order. <b>E5</b> takes the first record. <b>StrictRole</b> checks each record’s predicted answer for the known participant and takes the first exact match, abstaining if none. <b>Confirm</b> falls back to E5 first in that case. <b>Rule4</b> requires a matching name, role and color in the stored transcription. It abstains if that grammar check finds no match.</p>
<p>Every chosen record uses the same frozen Aligned reader for the requested role. When a policy accepts a record despite the missing transfer, the table below shows what differs in the actual record. “Other” means the known person is absent.</p>
<table id="failures"><thead><tr><th>Policy</th><th>Color</th><th>Role</th><th>Both</th><th>Other</th></tr></thead><tbody></tbody></table>
</details>
</section>
<nav aria-label="Browse examples">
<label>Show examples<select id="filter"></select></label>
<label>Find a cue<input id="search" type="search" placeholder="Name or color"></label>
<div class="inline"><button type="button" id="back">← Prev</button><button type="button" id="forward">Next →</button></div>
</nav>
<div class="inline small" id="status" aria-live="polite"></div>
<div id="empty" hidden>No matching cues. Try another filter or a shorter search.</div>
<section id="example">
<div id="pairbox"></div>
<p class="small" id="explain">The sentences below show the original records. The checks and answers come from stored model predictions. The stored transcription appears below a sentence whenever the two differ.</p>
<div id="view"></div>
<div class="inline" id="bottom"><button id="earlier" type="button">← Prev</button><button id="top" type="button">Back to cue</button><button id="later" type="button">Next →</button></div>
</section>
<footer>F666 · Frozen replay of 64 archives with 128 cues each. Each original archive contains 64 transfers. The matched control drops a low-ranked record that shares neither participant. The search keeps only four records. When the source is removed, a fifth record may enter the shortlist. Filtering changes the examples only. Totals always come from the full audit.</footer>
</main>
<script>
'use strict';
const db=__ARCHIVE__;
const el=(key)=>document.getElementById(key);
const fmt=n=>n.toLocaleString('en-US');
const escapeHTML=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const badge=(style,text)=>`<span class="${style}">${escapeHTML(text)}</span>`;
const label=['Giver','Receiver'];
const shown=s=>s===null?'Tied':escapeHTML(s);
const diffLabel={target:'Target',color:'Wrong color',role:'Wrong role',both:'Wrong color and role',unknown:'Other people'};
const cue=i=>db.questions[i%db.questions.length];
const why=(id,i)=>{
  const [,actor,color,r]=cue(i);
  if(id===db.pairs[i][0]) return 'target';
  if(db.owners[id][1-r]===actor) return 'color';
  if(db.owners[id][r]===actor) return db.events[id].split(' ')[3]===color?'role':'both';
  return 'unknown';
};
function cell(n){
  const pct=100*n/db.pairs.length;
  return `<td><b>${pct.toFixed(1)}%</b><small>${fmt(n)}</small><div class="bar"><i style="width:${pct}%"></i></div></td>`;
}
const header=(a)=>`<th scope="row">${escapeHTML(a)}</th>`;
db.stats.forEach((v,k)=>{
  const arm=db.names[k];
  el('results').tBodies[0].insertAdjacentHTML('beforeend',
     `<tr class="${arm==='StrictRole'?'focus':''}">${header(arm)}${cell(v.grounded)}${cell(v.rejected)}${cell(v.joint)}</tr>`);
  el('failures').tBodies[0].insertAdjacentHTML('beforeend',
     `<tr>${header(arm)}${['color','role','both','unknown'].map(w=>`<td>${fmt(v.errors[w])}</td>`).join('')}</tr>`);
});
function comparison(i,missing){
  const [target,backup]=db.pairs[i];
  const [top,picks,rule]=db.pairs[i][2+Number(missing)];
  const [,name,color,r]=cue(i);
  const expected=db.owners[target][r];
  const info=missing?'Transfer missing':'Transfer present';
  const dropped=missing?target:backup;
  const policies=db.names.map((arm,k)=>{
    const pos=picks[k];
    const id=top[pos];
    const verdict=pos<0?(missing?badge('ok','Rejected'):badge('bad','Missed')):
      id!==target?badge('bad',diffLabel[why(id,i)]):
      db.guesses[id][r]===expected?badge('ok','Grounded'):badge('bad','Reader error');
    return `<tr>${header(arm)}<td>${pos<0?'—':'#'+(pos+1)}</td><td>${pos<0?'Abstain':shown(db.guesses[id][r])}</td><td>${verdict}</td></tr>`;
  }).join('');
  const list=top.map((id,k)=>{
    const whyHere=why(id,i);
    const newEntry=missing&&!db.pairs[i][2][0].includes(id);
    const roleCheck=db.guesses[id][1-r]===name;
    return `<div class="item ${id===target?'target':''}">
       <div><b>#${k+1}</b><strong>${escapeHTML(db.events[id])}</strong></div>
       ${Object.hasOwn(db.changes,id)?`<p class="stored small">Stored &nbsp; ${escapeHTML(db.changes[id])}</p>`:''}
       <p class="inline">${badge(id===target?'ok':'neutral',diffLabel[whyHere])}${newEntry?badge('neutral','Promoted from fifth'):''}</p>
       <div class="small"><span>Known ${label[1-r].toLowerCase()} &nbsp;<strong>${shown(db.guesses[id][1-r])}</strong></span>
       <span>Asked ${label[r].toLowerCase()} &nbsp;<strong>${shown(db.guesses[id][r])}</strong></span></div>
       <div class="small"><span>Role check ${roleCheck?'matches':'fails'}</span><span>Grammar check ${rule & (1<<k)?'matches':'fails'}</span></div>
       </div>`;
  }).join('');
  return `<article><header><h3>${info}</h3><p>Expected &nbsp; <b>${missing?'Abstain':escapeHTML(expected)}</b></p>
    <p>Removed &nbsp; ${escapeHTML(db.events[dropped])}</p></header>
    <table aria-label="${info} decisions"><thead><tr><th>Policy</th><th>Rank</th><th>Answer</th><th>Outcome</th></tr></thead><tbody>${policies}</tbody></table>
    <details class="cards" ${window.innerWidth>790?'open':''}><summary>Four candidates in E5 order</summary>${list}</details></article>`;
}
const filters=['All pairs','StrictRole accepts the wrong color','StrictRole accepts the wrong role',
  'StrictRole misses color and role','StrictRole rejects, Confirm guesses','Rule4 accepts a missing record',
  'Target outside the original four','StrictRole corrects E5’s first address','StrictRole misses a present record'];
const has=(i,k)=>{
  const [target,,positive,negative]=db.pairs[i];
  const [top,picks]=negative;
  const strict=picks[2];
  if (k===0) return true;
  if (k<=3) return strict>=0 && why(top[strict],i)===['','color','role','both'][k];
  if (k===4) return strict<0;
  if (k===5) return picks[3]>=0;
  if (k===6) return !positive[0].includes(target);
  const chosen=positive[0][positive[1][2]];
  if (k===7) return positive[0][0]!==target && chosen===target;
  return chosen!==target;
};
const all=db.pairs.map((_,i)=>i);
const lists=filters.map((title,k)=>{
  const xs=all.filter(i=>has(i,k));
  el('filter').add(new Option(title+' · '+fmt(xs.length),String(k)));
  return xs;
});
let pool=all,at=0;
function paint(){
  const i=pool[at];
  el('earlier').disabled=el('later').disabled=el('back').disabled=el('forward').disabled=pool.length<2;
  el('empty').hidden=pool.length!==0;
  el('example').hidden=!pool.length;
  if(!pool.length){el('status').textContent='0 examples';return;}
  const [prompt,actor,color,asked]=cue(i);
  const src=db.pairs[i][0];
  el('status').innerHTML=`<span>${fmt(at+1)} of ${fmt(pool.length)} examples</span><span>Archive ${Math.floor(i/128)+1} &nbsp; · &nbsp; Pair #${i+1}</span>`;
  el('pairbox').innerHTML=`<h2>${escapeHTML(prompt)}</h2>
    <p>Known ${label[1-asked].toLowerCase()} &nbsp;<b>${escapeHTML(actor)}</b> &nbsp; · &nbsp; Box &nbsp;<b>${color}</b> &nbsp; · &nbsp; Requested role &nbsp;<b>${label[asked].toLowerCase()}</b></p>
    <p>Original transfer &nbsp; <b>${escapeHTML(db.events[src])}</b>${db.pairs[i][2][0].includes(src)?'':' &nbsp; '+badge('bad','Outside the top four')}</p>`;
  el('view').innerHTML=comparison(i,false)+comparison(i,true);
  try {history.replaceState(null,'','#'+(i+1));} catch(e) {}
}
function reset(){
  const needle=el('search').value.trim().toLowerCase();
  pool=lists[el('filter').selectedIndex].filter(i=>cue(i)[0].toLowerCase().includes(needle));
  at=0;paint();
}
el('filter').onchange=reset;
el('search').oninput=reset;
function step(n){
  if(pool.length){at=(at+n+pool.length)%pool.length;paint();}
}
el('back').onclick=()=>step(-1);
el('forward').onclick=()=>step(1);
function toCue(){el('status').scrollIntoView();}
el('earlier').onclick=()=>{step(-1);toCue();};
el('top').onclick=toCue;
el('later').onclick=()=>{step(1);toCue();};
function initial(){
  const n=Number(location.hash.slice(1));
  el('search').value='';
  el('filter').selectedIndex=0;
  pool=all;
  at=Number.isInteger(n)&&n>=1&&n<=all.length?n-1:0;
  paint();
}
window.addEventListener('hashchange',initial);
initial();
</script>
</html>"""


if __name__=="__main__":
    if len(sys.argv)!=5:
        sys.exit("usage: python -m e5_memory.absent_page MIXED CUES ABSENT OUTPUT_HTML")
    run(*map(Path,sys.argv[1:]))
