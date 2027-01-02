"""Make the offline F676 two-record demonstration from existing output."""
import argparse
import json
from pathlib import Path

import numpy as np


def build(folder, pieces):
    vocab = [bytes.fromhex(word).decode(errors='replace').strip() for word in json.loads(pieces.read_text())]
    report = json.loads((folder / 'results.json').read_text())['recursive']
    with np.load(folder / 'recursive.npz', allow_pickle=False) as data:
        x, truth, at, winner = (data[k] for k in ('x', 'truth', 'at', 'winner'))
    if winner.shape != (3, 8, 1280, 3, 4, 2) or winner.max() >= 29:
        raise ValueError('Expected all F676 recursive cases')
    streams = ('forward', 'reverse', 'repeat')
    parents = ('flat', 'disjoint', 'overlap')
    rules = ('none', 'window', 'words', 'source')
    totals = np.zeros((3, 3, 4), int)
    lookup = np.arange(8)[:, None, None], np.arange(1280)[None, :, None]
    for g, stream in enumerate(streams):
        for p, parent in enumerate(parents):
            for r, rule in enumerate(rules):
                selected = np.sort(winner[g, :, :, p, r], axis=-1)
                read = at[g][(*lookup, selected)]
                hits = (read == truth[g]).all((2, 3))
                scores = report[stream][parent][rule]
                if hits.sum(1).tolist() != scores['both']:
                    raise ValueError('Pair recount failed')
                if (read[:, :, 0] == read[:, :, 1]).all(-1).sum(1).tolist() != scores['same_source']:
                    raise ValueError('Source recount failed')
                totals[g, p, r] = hits.sum()
                if (g, p, r) == (0, 2, 1):
                    window = hits
                if (g, p, r) == (0, 2, 3):
                    source = hits
    # Include a case that distinguishes source from window and a genuine failure.
    cases = [(0, 0, 'First example')]
    for label, flag in [('Two windows copy the same words', source & ~window),
                        ('The source rule also misses', ~source)]:
        s, i = np.argwhere(flag)[0]
        cases.append((int(i), int(s), label))
    cases.extend([(82, 2, 'Another handoff'), (705, 5, 'Another pair of names')])
    samples = []
    for i, shift, name in cases:
        groups = []
        for g in range(3):
            words = [vocab[t] for t in x[g, 0, i]]
            if not all(np.array_equal(np.roll(x[g, 0, i], -s), x[g, s, i]) for s in range(8)):
                raise ValueError('Changing the shift changed the passage')
            groups.append(dict(words=words, truth=truth[g, :, i].tolist(), at=at[g, :, i].tolist(),
                               winners=winner[g, :, i].tolist()))
        samples.append(dict(name=name, row=i, shift=shift, groups=groups))
    return dict(samples=samples, totals=totals.tolist())


PAGE = r'''<!doctype html>
<html lang="en">
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Two memories or two copies? · F676</title>
<style>
:root{--ink:#152f32;--teal:#006d63;--mist:#ecf6f3;--soft:#476262;--line:#d4dedb}
*{box-sizing:border-box}
body{margin:0;background:#f6f8f6;color:var(--ink);font:16px/1.48 system-ui,sans-serif}
main{max-width:1050px;margin:auto;padding:28px 22px}
header,.row,.buttons{display:flex;gap:10px 16px;align-items:center;flex-wrap:wrap}
header,.row{justify-content:space-between}
header,a{color:var(--teal);font-size:.92rem;font-weight:650}
h1{font:500 clamp(2.2rem,5vw,3.4rem)/1.1 Georgia,serif;letter-spacing:-.04em;margin:14px 0}
h2{font-size:1.23rem;margin:0;letter-spacing:-.03em}
p{color:var(--soft);margin:9px 0}
section{margin:18px 0;padding:20px 24px;border:1px solid var(--line);background:white;border-radius:16px}
.buttons{gap:5px}
button,select{font:500 .94rem system-ui;background:#fff;color:var(--ink);padding:9px;border:1px solid #a8bdb8;max-width:100%;border-radius:8px;cursor:pointer}
button[aria-pressed=true]{background:var(--teal);color:white;border-color:var(--teal)}
button:hover,select:hover{box-shadow:0 0 0 1px var(--teal)}
:focus-visible{outline:3px solid #b55f00;outline-offset:3px}
label,small,.hint{font-size:.86rem;color:var(--soft)}
label{max-width:100%;font-weight:650}
select{display:block;margin-top:5px}
#settings{margin-top:14px;align-items:end}
#events{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:16px 0 10px}
.event{padding:13px;background:var(--mist);border-radius:9px}
.event div{font:1.21rem/1.5 Georgia,serif;margin:3px 0}
.event b,.good{color:var(--teal)}
table{width:100%;text-align:left;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{vertical-align:top;border-bottom:1px solid var(--line);padding:11px 6px}
th{font-weight:620}
thead th{font-size:.85rem;color:var(--soft)}
td small,th small{display:block;font-weight:400}
.miss{color:#a33f20;font-weight:600}
.good{font-weight:650}
#methods tbody tr:last-child{background:var(--mist)}
#note{padding-left:12px;border-left:3px solid var(--teal)}
#all td{font-size:1.04rem;font-weight:620}
@media(max-width:740px){
 main{padding:19px 12px}section{padding:15px 12px}#events{grid-template-columns:1fr}
 th,td{font-size:.84rem;padding:8px 4px}
 #methods,#methods tbody{display:block}
 #methods thead{position:absolute;clip-path:inset(100%);width:1px;height:1px}
 #methods tr{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));border-top:1px solid var(--line);padding:8px 0}
 #methods th,#methods td{border:0;padding:5px}
 #methods th,#methods td:last-child{grid-column:1/-1}
 #methods td::before{content:attr(data-label);display:block;color:var(--soft);font-size:.8rem}
 #all td,#all th{font-size:.78rem;padding:8px 2px}
 #all small{font-size:.74rem}
 button{font-size:.88rem}
}
</style>
<main>
<header><span>F676 · Two transfers</span><a href="overlap.html">← Explore overlapping windows</a></header>
<h1>Two memories or two copies?</h1>
<p>Two sentences can describe different transfers or repeat the very same words. We want one record of each occurrence. When neighboring groups share a child, the same high score can fill both places.</p>
<section>
<div class="row"><h2>1 &nbsp; Follow two statements</h2>
<div class="buttons" id="streams" role="group" aria-label="Order of the statements"></div></div>
<div class="row" id="settings">
<label>Example<select id="sample"></select></label>
<label>Shift in pieces<select id="shift"></select></label>
<label>How to group the windows<select id="parent">
<option value="2">Overlapping groups</option><option value="1">Separate groups</option><option value="0">One flat scan</option>
</select></label>
</div>
<div id="events" aria-live="polite"></div>
<p class="hint">Each source lists the positions of the giver, object and recipient, starting at 1. A shift moves pieces from the front of the passage to the end. Windows read eight pieces and advance by two.</p>
</section>
<section>
<h2>2 &nbsp; Decide what counts as a duplicate</h2>
<p id="view"></p>
<table id="methods" aria-label="Records kept in this example"><thead><tr><th>Rule</th><th>Record 1</th><th>Record 2</th><th>Result</th></tr></thead><tbody></tbody></table>
<p class="hint">Each record shows the giver, object and recipient, followed by the window number and the positions it copied. We sort the two records by window for scoring.</p>
<p id="note" aria-live="polite"></p>
</section>
<section>
<h2>3 &nbsp; Both occurrences recovered</h2>
<p id="den"></p>
<table id="all" aria-label="Correct pairs across all shifts"><thead><tr><th>Rule</th><th>Forward</th><th>Reverse</th><th>Repeat</th></tr></thead><tbody></tbody></table>
<p class="hint">Each order uses the same 1,280 cases across eight shifts, all with a ball. These are related tests. Correct positions tell us whether both events survived. They do not establish that the model understands the handoff.</p>
</section>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
const {samples,totals}=JSON.parse(document.getElementById('data').textContent);
const $=id=>document.getElementById(id);
const add=(parent,tag,text,css='')=>{
 const node=document.createElement(tag);node.textContent=text;node.className=css;parent.append(node);return node;
};
const eq=(a,b)=>a.every((x,i)=>x===b[i]);
const source=a=>a.map(i=>i+1).join(' · ');
const names=['Keep both','By window','By words','By position'];
const tips=['Allow duplicates','One per window','One per ordered word triple','One per ordered position triple'];
let stream=2;
function show(){
 const item=samples[+$('sample').value],s=+$('shift').value,p=+$('parent').value;
 const rec=item.groups[stream],truth=rec.truth[s];
 const words=a=>a.map(i=>rec.words[(i+s)%64]);
 [...$('streams').children].forEach((el,i)=>el.setAttribute('aria-pressed',String(i===stream)));
 $('events').replaceChildren();
 truth.forEach((v,i)=>{
  const box=add($('events'),'div','','event'),start=24+i*16;
  add(box,'b','Statement '+(i+1));
  add(box,'div',rec.words.slice(start,start+8).join(' ').replace(' .','.'));
  add(box,'small','Source '+source(v));
 });
 $('view').textContent=['A single scan chooses the two highest scores.','Each group keeps the best two of its children. Groups have up to four children and share none.','Groups of four advance by two at each level. The same child can reach the root along several paths.'][p];
 const body=$('methods').tBodies[0],all=$('all').tBodies[0];body.replaceChildren();all.replaceChildren();
 rec.winners[s][p].forEach((pair,r)=>{
  const tr=body.insertRow(),heading=add(tr,'th',names[r]);heading.scope='row';add(heading,'small',tips[r]);
  const ids=[...pair].sort((a,b)=>a-b),chosen=ids.map(i=>rec.at[s][i]);
  chosen.forEach((a,i)=>{
   const td=add(tr,'td',words(a).join(' · '));
   td.dataset.label='Record '+(i+1);add(td,'small','W'+(ids[i]+1)+' · '+source(a));
  });
  const valid=chosen.every((a,i)=>eq(a,truth[i]));
  const verdict=valid?'Both correct':ids[0]===ids[1]?'Same window twice':eq(...chosen)?'Same source twice':'Missed a source';
  add(tr,'td',verdict,valid?'good':'miss').dataset.label='Result';
  const agg=all.insertRow();add(agg,'th',names[r]).scope='row';
  totals.forEach(v=>{
   const n=v[p][r],cell=add(agg,'td',(100*n/10240).toFixed(2)+'%');
   add(cell,'small',n.toLocaleString('en-US'));
  });
 });
 $('note').textContent=stream===2?'Both sentences use the same words. A rule that rejects repeated words has to discard one. Source positions distinguish the two occurrences.':'Two different windows can still copy the same three positions. Checking positions lets the next distinct proposal compete for the second place.';
 $('den').textContent=$('parent').selectedOptions[0].text+' · Correct pairs out of 10,240 per column, across all shifts.';
}
['Forward','Reverse','Repeat'].forEach((label,i)=>{
 const button=add($('streams'),'button',label);button.onclick=()=>{stream=i;show()};
});
samples.forEach((item,i)=>$('sample').add(new Option(item.name,i)));
for(let i=0;i<8;i++)$('shift').add(new Option(i,i));
$('sample').onchange=()=>{
 const index=+$('sample').value;
 $('shift').value=samples[index].shift;
 if(index===1||index===2){stream=0;$('parent').value=2}
 show();
};
$('shift').onchange=$('parent').onchange=show;
show();
</script>
</html>'''


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('input_dir', 'pieces_json', 'output_html'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    encoded = json.dumps(build(args.input_dir, args.pieces_json), separators=(',', ':')).replace('<', r'\u003c')
    args.output_html.write_text(PAGE.replace('__DATA__', encoded), encoding='utf-8')
