"""Offline F677 length comparison. Validate the display against the saved arrays."""
import argparse
import json
from pathlib import Path

import numpy as np


SCHEDULES = ('8', '4', '2', '1', 'edges')
N = 13824


def build(folder, pieces):
    vocab = [bytes.fromhex(s).decode(errors='replace').strip() for s in json.loads(pieces.read_text())]
    report = json.loads((folder / 'results.json').read_text())
    out = []
    rows = np.arange(N)[:, None]
    # The same forward handoff, eight-piece prefix and seven-piece gap at all lengths.
    case = 768
    for k in range(7, 12):
        with np.load(folder / f'size{k}.npz', allow_pickle=False) as f:
            x, truth, at, edges, chosen = (f[name] for name in ('x','truth','at','starts','winner'))
        if x.shape != (N, 64) or truth.shape != (N, 2, 3):
            raise ValueError(f'Unexpected shape for length {k}')
        first = truth.min(axis=2).astype(int)
        last = truth.max(axis=2).astype(int)
        sentences = []
        for index, start in enumerate((8, 8+k+7)):
            words = [vocab[w] for w in x[case, start:start+k]]
            slots = (truth[case, index].astype(int)-start).tolist()
            if not (min(slots) >= 0 and max(slots) < k and words[-1] == '.'):
                raise ValueError('Invalid example')
            sentences.append(dict(words=words, slots=slots))
        table = {}
        for j, name in enumerate(SCHEDULES):
            windows = edges if name == 'edges' else np.arange(0, 57, int(name))[None, :]
            starts = windows[:, :, None]
            cover = ((starts <= first[:, None]) & (starts + 8 > last[:, None])).any(1).all(1)
            proposals = at[rows, windows]
            available = (proposals[:, :, None] == truth[:, None]).all(3).any(1).all(1)
            winner = at[rows, np.sort(chosen[:, j], axis=1)]
            both = (winner == truth).all((1, 2))
            if (both & ~available).any() or (available & ~cover).any():
                raise ValueError('Inconsistent stage counts')
            scores = dict(covered=int(cover.sum()), available=int(available.sum()), both=int(both.sum()),
                          by_stream=both.reshape(3, -1).sum(1).tolist())
            if any(report[str(k)][name][field] != value for field, value in scores.items()):
                raise ValueError(f'Recount differs at length {k}, schedule {name}')
            table[name] = dict(**scores, windows=windows.shape[1],
                               example=[bool(a[case]) for a in (cover, available, both)])
        out.append(dict(k=k, sentences=sentences, scores=table))
    return out


PAGE = r'''<!doctype html>
<html lang="en">
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>How far can eight pieces reach? · F677</title>
<style>
:root{--ink:#152f32;--soft:#476261;--teal:#006d63;--line:#d5e1de;--mist:#e9f5f1}
*{box-sizing:border-box}
body{margin:0;background:#f6f8f6;color:var(--ink);font:16px/1.48 system-ui,sans-serif}
main{max-width:1030px;margin:auto;padding:28px 22px}
header,.row{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
header,a{font-weight:650;color:var(--teal);font-size:.93rem}
h1{font:500 clamp(2.2rem,5vw,3.45rem)/1.12 Georgia,serif;letter-spacing:-.045em;margin:14px 0}
h2{font-size:1.22rem;letter-spacing:-.025em;margin:0}
p{margin:9px 0;color:var(--soft);max-width:91ch}
section{background:white;border:1px solid var(--line);border-radius:16px;margin-top:18px;padding:20px 24px}
small,label,.hint{font-size:.86rem;color:var(--soft)}
label{font-weight:650;max-width:100%}
select,button{font:500 .93rem system-ui;min-width:38px;background:white;color:var(--ink);padding:8px;border:1px solid #abc0bb;cursor:pointer;border-radius:8px;max-width:100%}
button:hover,select:hover{box-shadow:0 0 0 1px var(--teal)}
button[aria-pressed=true]{background:var(--teal);color:white;border-color:var(--teal)}
:focus-visible{outline:3px solid #ba6000;outline-offset:3px}
table{border-collapse:collapse;width:100%;text-align:left;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid var(--line);padding:9px}
th{font-size:.91rem}
td{font-size:1.08rem;font-weight:650;width:26%}
td small{display:inline-block;margin-left:.5em;font-weight:400;font-size:.8rem}
td div{height:6px;background:#e1eae7;border-radius:4px;overflow:hidden;margin-top:5px}
td span{height:100%;display:block;background:#547581}
td:nth-child(3) span{background:#7160a2}
td:last-child span{background:var(--teal)}
.active{background:var(--mist)}
#loss{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-top:12px}
#loss div{background:#f1f5f4;border-radius:8px;padding:10px}
#loss div:last-child{background:var(--mist);color:var(--teal)}
#loss strong{display:block;font-size:1.2rem}
#words{margin:12px 0}
.sentence{display:flex;flex-wrap:wrap;gap:4px;margin:6px 0}
.sentence span{padding:5px 8px;border-radius:6px;background:#eff3f2;font-weight:550}
.sentence .role{background:#ffecb9;color:#352b11}
.sentence small{display:block;color:#4d5c58;font-weight:450;font-size:.78rem}
#span{font-weight:650;color:var(--ink)}
#verdict{padding:10px 14px;border-left:3px solid var(--teal);background:var(--mist)}
@media(max-width:700px){
 main{padding:18px 12px}section{padding:14px 11px}
 th,td{padding:7px 3px;font-size:.85rem}td small{display:block;margin:0}
 button{font-size:.85rem;padding:8px 6px;min-width:34px}select{display:block;margin-top:4px}
 #loss{grid-template-columns:repeat(2,1fr)}.sentence span{font-size:.89rem;padding:4px 6px}
}
</style>
<main>
<header><span>F677 · Sentence length</span><a href="pairs.html">← Compare two memories</a></header>
<h1>How far can eight pieces reach?</h1>
<p>Each passage contains two transfers. A window reads eight pieces and proposes one giver, object and recipient. The tree keeps two records from distinct source positions. What happens when the sentences grow?</p>
<section>
<div class="row"><h2>1 &nbsp; Follow the two transfers</h2>
<label>Window placement <select id="schedule">
<option value="1">Every piece · 57 windows</option>
<option value="2">Every 2 pieces · 29 windows</option>
<option value="4">Every 4 pieces · 15 windows</option>
<option value="8">Every 8 pieces · 8 windows</option>
<option value="edges">Punctuation first · 15 windows</option>
</select></label></div>
<p class="hint" id="scheduleInfo"></p>
<p><b>Covered</b> means each transfer had a window containing its three required words. <b>Proposed</b> means the windows proposed both correct triples. <b>Kept</b> means both survived in the final pair with the right source positions.</p>
<table aria-label="Complete pairs by sentence length">
<thead><tr><th>Pieces</th><th>Covered</th><th>Proposed</th><th>Kept</th></tr></thead>
<tbody id="scores"></tbody></table>
<p class="hint">Each row counts 13,824 passages of 64 pieces. Both transfer sentences have the listed length, counting the period. Choose a length to inspect its losses below.</p>
</section>
<section aria-live="polite">
<h2 id="chosen"></h2>
<div id="loss"></div>
<p id="streams"></p>
<p id="verdict"></p>
</section>
<section>
<h2>3 &nbsp; See the same handoff at this length</h2>
<p class="hint">Gold marks the three required words. Both outer words and everything between them must fit inside one eight-piece window for that transfer.</p>
<div id="words"></div>
<p id="span"></p>
<p id="example"></p>
<small>This example uses the first forward pair with eight pieces before it and seven between the sentences. The table also includes the reverse order, identical repeats and other spacings. All tests use scripted text and one frozen model.</small>
</section>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
const data=JSON.parse(document.getElementById('data').textContent);
const $=id=>document.getElementById(id);
const number=n=>n.toLocaleString('en-US'), pct=(n,N=13824)=>(100*n/N).toFixed(2)+'%';
function add(parent,tag,text,cls=''){
 const el=document.createElement(tag);el.textContent=text;el.className=cls;parent.append(el);return el;
}
let size=10;
function show(){
 const mode=$('schedule').value;
 $('scheduleInfo').textContent=mode==='edges'?'Start at sentence boundaries first, then one piece later. Fill any remaining places with regular starts every four pieces.':'Start at the first piece, then advance by '+mode+(mode==='1'?' piece.':' pieces.')+' Stop at the last complete window.';
 const body=$('scores');body.replaceChildren();
 for(const item of data){
  const tr=body.insertRow(),th=add(tr,'th','');th.scope='row';
  const b=add(th,'button',item.k);b.setAttribute('aria-pressed',String(size===item.k));
  b.setAttribute('aria-label','Inspect '+item.k+' pieces');
  b.onclick=()=>{size=item.k;show();body.querySelector('[aria-pressed=true]').focus({preventScroll:true})};
  if(item.k===size)tr.className='active';
  for(const field of ['covered','available','both']){
   const n=item.scores[mode][field],cell=add(tr,'td',pct(n));
   add(cell,'small',number(n));add(add(cell,'div',''),'span','').style.width=pct(n);
  }
 }
 const item=data.find(x=>x.k===size),v=item.scores[mode],{covered,available,both}=v;
 $('chosen').textContent='2   Where pairs are lost at '+size+' pieces';
 $('loss').replaceChildren();
 for(const [n,text] of [[13824-covered,'Outside coverage'],[covered-available,'Missing a proposal'],[available-both,'Lost in selection'],[both,'Both kept']]){
  const cell=add($('loss'),'div','');add(cell,'strong',number(n));add(cell,'small',text);
 }
 $('streams').textContent=['Forward','Reverse','Repeated'].map((name,i)=>name+' '+pct(v.by_stream[i],4608)).join('   ·   ')+' (4,608 passages each).';
 $('verdict').textContent=v.by_stream.every(n=>10*n>=9*4608)?'This setting recovered at least 90% of pairs in every order.':'This setting fell short of 90% in at least one order.';
 $('words').replaceChildren();
 for(const sentence of item.sentences){
  const row=add($('words'),'div','','sentence');
  sentence.words.forEach((word,i)=>{
   const j=sentence.slots.indexOf(i),piece=add(row,'span',word,j>=0?'role':'');
   add(piece,'small',j<0?i+1:(i+1)+' · '+['Giver','Object','Recipient'][j]);
  });
 }
 const slots=item.sentences[0].slots,span=Math.max(...slots)-Math.min(...slots)+1;
 $('span').textContent='The required words span '+span+' pieces. '+(span>8?'Even trying every window cannot fit all three together.':'They can fit together if a window starts in the right place.');
 $('example').textContent='In this example, '+(!v.example[0]?'the chosen windows missed part of a transfer.':!v.example[1]?'both transfers fit, but at least one lacked a correct proposal.':!v.example[2]?'both transfers had correct proposals, but the tree lost one or both.':'both transfers survived exactly.');
}
$('schedule').onchange=show;show();
</script>
</html>'''


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('input_dir','pieces_json','output_html'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    payload = json.dumps(build(args.input_dir, args.pieces_json), separators=(',', ':')).replace('<', r'\u003c')
    args.output_html.write_text(PAGE.replace('__DATA__', payload), encoding='utf-8')
