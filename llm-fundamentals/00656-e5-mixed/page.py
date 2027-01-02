"""Standalone inspector for F656. Every cell comes from the audited predictions."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer


def build(out,qwen):
    audit = json.loads((out/"audit.json").read_text())
    for f,h in audit["files"].items():
        if sha256((out/f).read_bytes()).hexdigest()!=h:
            raise ValueError(f)
    rows = json.loads((out/"test.json").read_text())["rows"]
    events = json.loads((out/"events.json").read_text())
    tok = Tokenizer.from_file(str(qwen/"tokenizer.json"))
    arms = ("Aligned","Prior","Text","OracleNames","Deranged","Reversed","Swap")
    predictions = {arm:[r["pred"][arm] for r in rows] for arm in arms}
    inputs = {}
    with np.load(out/"words.npz") as data:
        for arm in arms:
            inputs[arm] = [tok.decode(row.tolist()).rstrip() for row in data[arm]]
    if inputs["Text"]!=events or [r["event"] for r in rows[::2]]!=events:
        raise ValueError("transcription order changed")
    old = [events[i*64].split()[0] for i in range(16)]
    new = [events[i*4].split()[-1].removesuffix(".") for i in range(16)]
    gold = [r["gold"] for r in rows]
    for arm,pred in predictions.items():
        wins = [p for p in range(512) if all(pred[q]==gold[q] for base in (0,4096)
                                             for q in range(base+8*p,base+8*p+8))]
        if wins!=audit["scores"][arm]["solved"]:
            raise ValueError("answer mismatch")
    payload = json.dumps(dict(old=old,new=new,inputs=inputs,answers=predictions,gold=gold),
                         separators=(",",":"),allow_nan=False).replace("<",r"\u003c")
    (out/"index.html").write_text(PAGE.replace("__DATA__",payload))


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>F656 · Two learning phases, one transfer</title>
<style>
*{box-sizing:border-box}
body{margin:auto;padding:clamp(12px,2.7vw,38px);max-width:1320px;background:#f5f5ef;color:#182f35;
font:15px/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}
header,.row,.controls{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header{border-top:3px solid;padding-top:12px;font:700 12px ui-monospace,monospace;
letter-spacing:.1em;justify-content:space-between}
h1{font:500 clamp(32px,4vw,50px)/1.05 Georgia,serif;letter-spacing:-.04em;margin:24px 0 10px}
p{max-width:90ch;margin:8px 0 15px}h2{margin:0;font-size:20px;letter-spacing:-.025em}
label,footer,.sub{font-size:13px;color:#52696a}
.controls{align-items:end;margin-bottom:14px}
select,button{font:inherit;color:inherit;cursor:pointer}
select{display:block;padding:6px 10px;min-height:38px;font-size:15px;border:1px solid #91a8a4;
background:white;border-radius:6px;color:#182f35;margin-top:3px;max-width:100%}
#summary{font-weight:700;border-left:3px solid #006c70;padding-left:10px}
main{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(375px,1fr);gap:18px;margin:20px 0;align-items:start}
section{border:1px solid #d2ddd7;border-radius:12px;background:#fffefa;min-width:0;padding:clamp(10px,2vw,20px)}
#map{display:grid;grid-template-columns:44px repeat(16,minmax(0,1fr));gap:3px;margin:14px 0}
.axis{font-size:12px;align-self:center;justify-self:end}.vert{writing-mode:vertical-rl;
transform:rotate(180deg);justify-self:center;align-self:end}
.cell{background:#f0d6c6;border:none;line-height:1;font-size:12px;border-radius:3px;
padding:0;aspect-ratio:1;min-width:0;display:flex;align-items:center;justify-content:center}
.cell.mid{background:#f6ead6}.cell.near{background:#bcdfd5}.cell.yes{background:#006c70;color:white}
.cell[aria-pressed=true]{outline:2px solid #162c34;outline-offset:1px}
.row{justify-content:space-between}.step{padding:6px 10px;background:white;border:1px solid #91a8a4;border-radius:6px}
.item{padding:10px 0;border-top:1px solid #d2ddd7}.answer{display:inline-block;min-width:46%;font-size:13px}
.good{color:#006467}.bad{color:#a53d22;font-weight:700}
.record{font-size:14px;color:#58676a;margin-bottom:5px;overflow-wrap:anywhere}
#details{margin-top:8px}#next{font-size:13px}
@media(max-width:920px){main{grid-template-columns:1fr}section{max-width:680px;width:100%;margin:auto}}
@media(max-width:540px){header{font-size:10px}#map{gap:2px;grid-template-columns:34px repeat(16,minmax(0,1fr))}
.axis,.cell{font-size:10px}.controls{gap:9px}.answer{display:block}label,select{width:100%}}
</style></head><body>
<header><span>F656 &nbsp; / &nbsp; ASSOCIATIVE MEMORY</span><span>256 NEW PAIRS</span></header>
<h1>Two learning phases, one transfer</h1>
<p>Each sentence pairs one person from the original training set with one from the update.
All names were familiar. These people had never appeared together in training.</p>
<div class="controls">
<label>Memory readout<select id="arm"></select></label>
<label>Box color<select id="color"><option>Red</option><option>White</option></select></label>
<label>Wording<select id="family"><option>Both wordings</option><option>Gave or received</option>
<option>Handed or took</option></select></label>
</div>
<p id="summary"></p>
<main><section><h2>Correct answers for each pair</h2>
<p class="sub">The original names run down the left and the incoming names across the top.
Select a square to see the exact inputs and answers. Dark teal means every answer was correct.</p>
<div id="map"></div>
<div id="caption" class="sub"></div>
</section>
<section><div class="row"><h2 id="names"></h2><button class="step" id="next">Next error →</button></div>
<p id="pair" class="sub" aria-live="polite"></p><div id="details"></div></section></main>
<footer>The first line shows the actual event. The second line shows the words that reached the frozen reader.
Each question asks who had the box before or after the transfer. The reader has the address of the event.
A tie is an error. Scores on this fixed grid do not establish performance on new people or free text.</footer>
<script>
const data=__DATA__
const el=id=>document.getElementById(id)
const info={
 Aligned:['Updated with direct E5 input','The name positions have access to the original memory vector as well as the hidden features.'],
 Prior:['Previous readout','Only the hidden features feed the two names.'],
 Text:['Original sentence','A check on the frozen reader with the correct sentence.'],
 OracleNames:['Correct names supplied','The previous readout with just the two names corrected.'],
 Deranged:['Shuffled during fitting','The extra input was shuffled across examples during learning.'],
 Reversed:['Reversed extra input','The added coordinates describe the opposite order.'],
 Swap:['Names from another pair','The two predicted names come from different people in the same setting.']}
for(const [k,v] of Object.entries(info))el('arm').add(new Option(v[0],k))
let focus=0
const metric=()=>el('family').selectedIndex
const arm=()=>el('arm').value
const qs=p=>[0,1].filter(f=>!metric()||f===metric()-1).flatMap(f=>Array.from({length:8},(_,j)=>
    4096*f+2048*el('color').selectedIndex+8*p+j))
const hit=q=>data.answers[arm()][q]===data.gold[q]
const name=p=>data.old[p>>4]+' and '+data.new[p%16]
const errors=p=>qs(p).some(q=>!hit(q))
function node(parent,kind,styles,text){
 const n=document.createElement(kind);n.className=styles;n.textContent=text;parent.append(n);return n
}
function inspect(p){
 focus=p
 document.querySelectorAll('.cell').forEach((e,i)=>e.setAttribute('aria-pressed',String(i===p)))
 const group=qs(p),out=el('details')
 el('names').textContent=name(p)
 el('pair').textContent=group.filter(hit).length+' of '+group.length+' correct for this pair.'
 out.replaceChildren()
 for(const q of group.filter(q=>!(q%2))){
  const block=node(out,'div','item','')
  node(block,'strong','',data.inputs.Text[q/2])
  node(block,'div','record','Reader saw “'+data.inputs[arm()][q/2]+'”')
  for(const i of [q,q+1]){
   const answer=data.answers[arm()][i]??'Tie'
   node(block,'span','answer '+(hit(i)?'good':'bad'),(i%2?'After · ':'Before · ')+answer+
     (hit(i)?' ✓':' → '+data.gold[i]))
  }
 }
}
function draw(){
 const box=el('map'),n=qs(0).length
 box.replaceChildren()
 node(box,'span','','')
 for(const k of data.new)node(box,'span','axis vert',k)
 let solved=0,total=0
 for(let p=0;p<256;p++){
  if(!(p%16))node(box,'span','axis',data.old[p>>4])
  const v=qs(p).filter(hit).length
  total+=v;solved+=(v===n)
  const cell=node(box,'button','cell '+(v===n?'yes':v>=.75*n?'near':v>=.5*n?'mid':''),v)
  cell.title=name(p)+' · '+v+' of '+n
  cell.setAttribute('aria-label',cell.title)
  cell.addEventListener('click',()=>inspect(p))
 }
 el('summary').textContent=solved+' of 256 pairs solved completely · '+total+' of '+(n*256)+' answers correct'
 el('caption').textContent=info[arm()][1]
 el('next').disabled=solved===256
 inspect(focus)
}
el('next').addEventListener('click',()=>{for(let j=1;j<=256;j++){const p=(focus+j)%256;if(errors(p)){inspect(p);break}}})
for(const k of ['arm','family','color'])el(k).addEventListener('change',draw)
draw()
</script></body></html>"""


if __name__=="__main__":
    build(*map(Path,sys.argv[1:]))
