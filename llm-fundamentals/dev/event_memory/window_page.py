"""Make a self-contained F675 explorer from the saved examples and source counts."""
import argparse
import json
import math
from pathlib import Path


def check(data):
    rows = data['examples']
    if len(rows) != 64 or {(x['template'], x['shift']) for x in rows} != {
            (t, s) for t in range(8) for s in range(8)}:
        raise ValueError('Expected all 64 combinations of wording and shift')
    sentences = {}
    for r in rows:
        start = 24 - r['shift']
        if len(r['words']) != 64 or len(r['truth']) != 3 or not all(
                start <= t < start + 8 for t in r['truth']):
            raise ValueError('Invalid passage or event location')
        original = r['words'][start:start+8]
        if sentences.setdefault(r['template'], original) != original:
            raise ValueError('Changing the cut changed the transfer')
        if len(r['scores']) != 57 or len(r['at']) != 57 or not all(map(math.isfinite, r['scores'])):
            raise ValueError('Expected one finite score per eight-piece window')
        for i, positions in enumerate(r['at']):
            if len(positions) != 3 or not all(i <= t < i + 8 for t in positions):
                raise ValueError('A copied word came from outside its window')
    for stride in (8, 4, 2, 1):
        if 'counts' in data:
            hits = data['counts'][str(stride)]
            if len(hits) != 8 or not all(isinstance(n, int) and 0 <= n <= 10240 for n in hits):
                raise ValueError('Expected one count per shift')


PAGE = r'''<!doctype html>
<html lang="en">
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Overlapping windows · F675</title>
<style>
:root{--ink:#152f32;--soft:#456261;--teal:#006b62;--line:#ccdad7;--mist:#e6f4f0;--red:#a2341e}
*{box-sizing:border-box}
body{margin:0;background:#f6f8f6;color:var(--ink);font:16px/1.48 system-ui,sans-serif}
main{max-width:1060px;margin:auto;padding:28px 24px 48px}
h1{font:500 clamp(2.1rem,5vw,3.35rem)/1.12 Georgia,serif;letter-spacing:-.045em;margin:12px 0}
h2{margin:0;font-size:1.22rem;letter-spacing:-.02em}
header,.row,.group,.buttons{display:flex;flex-wrap:wrap;gap:9px 14px;align-items:center}
header,.row{justify-content:space-between}
header,.label{font-size:.87rem;font-weight:680;color:var(--teal)}
a,summary{color:var(--teal);font-weight:620;text-underline-offset:4px}
p{margin:8px 0;color:var(--soft)}
section,details{padding:18px 23px;margin-top:17px;border-radius:16px;border:1px solid #d7e2df;background:white}
details{padding-block:13px}
summary{cursor:pointer}
small,.hint{font-size:.87rem;line-height:1.47;color:var(--soft)}
label{font-size:.86rem;font-weight:620;color:var(--soft);max-width:100%}
select,button{background:white;border:1px solid #a5bdb9;border-radius:8px;padding:7px 10px;font:500 .95rem system-ui;color:var(--ink);cursor:pointer;min-height:38px;max-width:100%}
select{display:block;margin-top:4px}
.buttons{gap:5px}
button[aria-pressed=true]{background:var(--teal);color:white;border-color:var(--teal)}
button:hover,select:hover{box-shadow:0 0 0 1px var(--teal)}
:focus-visible{outline:3px solid #b66100;outline-offset:3px}
#samples{margin-top:15px;align-items:end}
#example{max-width:100%}
#shifts button{min-width:34px;padding:6px}
#count{font-size:.9rem;padding:9px 12px;background:var(--mist);border-radius:8px;margin-top:12px}
#controls{margin-top:12px}
.window{display:grid;grid-template-columns:90px repeat(8,minmax(0,1fr));gap:5px;margin:8px 0;align-items:stretch}
.window span,.window strong{display:flex;flex-direction:column;justify-content:center;text-align:center;overflow-wrap:anywhere;border-radius:6px;position:relative;background:#f0f4f3;padding:7px 1px;font-size:.92rem}
.window strong{text-align:left;background:white;font-weight:600}
.window small{font-size:.75rem;color:#4c5c5a}
.window .transfer{background:#ffecb9}
.window .shared{border-bottom:3px solid #4584ad}
.window .picked{box-shadow:inset 0 0 0 2px var(--teal)}
.window .borrowed{box-shadow:inset 0 0 0 2px var(--red)}
.window .best{color:var(--teal)}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{text-align:left;border-bottom:1px solid var(--line);padding:7px 4px;font-size:.93rem}
th{font-weight:620}
td small{margin-left:.45em}
.bad{color:var(--red);text-decoration:underline;text-underline-offset:3px}
.good{color:var(--teal)}
#status{font-weight:620}
#levels{margin:10px 0}
#levels span{color:var(--soft)}
.parent{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:6px;margin-top:10px}
.parent b{grid-column:1/-1;font-size:.9rem}
.parent button{padding:7px 3px;text-align:left;font-size:.94rem}
.parent small,.parent span{display:block;padding:0 5px;overflow-wrap:anywhere}
.parent .kept{background:var(--mist);border:2px solid var(--teal)}
.parent .shared{border-bottom:4px solid #4584ad}
.parent small{font-size:.8rem}
#rates td,#rates th{text-align:center;font-size:.8rem;padding:4px 1px}
#rates button{font-size:.83rem;width:100%;padding:1px}
#rates button small{display:block;margin:0;font-size:.75rem;color:inherit}
#scroll{overflow:auto}
#rates{min-width:645px}
[hidden]{display:none!important}
@media(max-width:720px){
 main{padding:17px 12px 32px}section,details{padding:15px 12px}
 .window{grid-template-columns:repeat(4,minmax(0,1fr))}
 .window strong{grid-column:1/-1;display:block;padding:0}
 .window strong small{margin-left:8px}
 .parent{grid-template-columns:repeat(2,minmax(0,1fr))}
 td,th{font-size:.84rem;padding:7px 2px}td small{display:block;margin:0}
 #shifts button{min-width:25px;flex:1}
 #shifts{gap:4px}#shifter{width:100%}
}
</style>
<main>
<header><span>F675 · Single transfers</span><a href="boundaries.html">Fixed cuts</a><a href="index.html">Compare readers</a></header>
<h1>What does overlap change?</h1>
<p>One sentence tells us who gave what to whom. Change how we cut the text, then change how the tree groups the summaries. Follow the same words from the passage to the final answer.</p>
<section>
<div class="row"><h2>1 &nbsp; Read eight pieces at a time</h2><div class="group">
<span class="label">Advance by</span><div id="strides" class="buttons" role="group" aria-label="Window advance in pieces"></div></div></div>
<div id="samples" class="row">
<label>Transfer sentence<select id="example"></select></label>
<div id="shifter"><span class="label">Shift the passage by</span><div class="buttons" id="shifts" role="group" aria-label="Passage shift in pieces"></div></div>
</div>
<p class="hint">Each passage has 64 pieces, counting punctuation. A shift moves that many pieces from the front to the end. An advance of 4 reuses half of each window.</p>
<div id="count" aria-live="polite"></div>
<div id="controls" class="row"><label>Inspect two neighboring windows<select id="pair"></select></label>
<div class="buttons"><button id="focus">Find transfer</button><button id="home">Find winner</button></div></div>
<div id="windows"></div>
<p class="hint">Gold marks the transfer. A blue line marks the overlap. Each window copies three words. Green outlines mark correct choices and red outlines mark mistakes. Numbers show passage positions.</p>
<table aria-label="Final answer and true origins"><thead><tr><th>Source</th><th>Giver</th><th>Object</th><th>Recipient</th></tr></thead><tbody id="roles"></tbody></table>
<p id="status" aria-live="polite"></p>
</section>
<section>
<div class="row"><h2>2 &nbsp; Group four summaries at a time</h2>
<div class="group"><span class="label">Advance by</span><div id="steps" class="buttons" role="group" aria-label="Group advance in summaries"></div></div></div>
<p>Each group copies the entire highest-scoring child. The next level repeats the same operation. The last group can be smaller. With an advance of 2, two children feed both neighboring groups.</p>
<div id="levels" class="buttons" role="group" aria-label="Inspect a level"></div>
<div class="row"><label>Neighboring groups<select id="parents"></select></label><small id="cost"></small></div>
<div id="groups"></div>
<p class="hint">Green marks the winner. A blue line marks a shared child. Click a child to inspect its original window above. Ties go to the left.</p>
<p id="summary"></p>
</section>
<details id="totals">
<summary>Compare all shifts and window advances</summary>
<p class="hint">Each cell counts transfers with all three original words copied from the correct positions, out of 10,240 passages. Select a cell to inspect the corresponding example.</p>
<div id="scroll"><table id="rates" aria-label="Source accuracy by shift and advance"></table></div>
</details>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
const {examples,counts}=JSON.parse(document.getElementById('data').textContent);
const $=id=>document.getElementById(id);
const number=n=>n.toLocaleString('en-US'), rate=n=>(100*n/10240).toFixed(2)+'%';
const add=(parent,tag,text,cls='')=>{
 const e=document.createElement(tag);e.textContent=text;e.className=cls;parent.append(e);return e;
};
const button=(parent,text,action,pressed=false)=>{
 const b=add(parent,'button',text);b.onclick=action;b.setAttribute('aria-pressed',String(pressed));return b;
};
const range=n=>Array.from({length:n},(_,i)=>i);
const strides=[8,4,2,1], shifts=range(8);
let advance=4,shift=4,step=2,level=1,row,tree,winner;
function controls(id,values,change){
 for(const n of values){
  const b=button($(id),n,()=>{change(n);update()});
  b.value=n;
 }
}
function mark(id,n){
 for(const b of $(id).children)b.setAttribute('aria-pressed',String(+b.value===n));
}
function find(t,s){return examples.find(r=>r.template===t&&r.shift===s)}
function group(children,hop){
 const next=[];
 for(let start=0;start<children.length;start+=hop){
  const batch=children.slice(start,start+4);
  const best=batch.reduce((a,b)=>row.scores[b.win]>row.scores[a.win]?b:a);
  next.push({win:best.win,children:batch,best,start});
  if(start+4>=children.length)break;
 }
 return next;
}
function build(hop){
 const levels=[range(56/advance+1).map(i=>({win:i*advance}))];
 while(levels.at(-1).length>1)levels.push(group(levels.at(-1),hop));
 return levels;
}
function pickPair(select,n,index,prefix){
 select.replaceChildren();
 for(let i=0;i<Math.max(1,n-1);i++){
  select.add(new Option(prefix+(n>1?'s ':' ')+(i+1)+(n>1?' and '+(i+2):'')+' of '+n,i));
 }
 select.value=Math.max(0,Math.min(index,n-2));
}
const label=i=>'W'+(i/advance+1);
function showWindows(){
 $('windows').replaceChildren();
 const a=+$('pair').value*advance;
 for(const start of [a,a+advance]){
  const line=add($('windows'),'div','','window');
  const title=add(line,'strong',label(start)+(start===winner?' · final':''),start===winner?'best':'');
  add(title,'small','Score '+row.scores[start].toFixed(3));
  for(let k=start;k<start+8;k++){
   const el=add(line,'span',row.words[k]);
   const fields=['Giver','Object','Recipient'];
   const labels=fields.filter((_,j)=>row.at[start][j]===k);
   add(el,'small',[k+1,...labels].join(' · '));
   if(k>=24-shift&&k<32-shift)el.classList.add('transfer');
   if(k>=a+advance&&k<a+8)el.classList.add('shared');
   if(labels.length)el.classList.add(row.at[start].every((p,j)=>p!==k||row.truth[j]===k)?'picked':'borrowed');
  }
 }
}
function focusWindow(start){
 $('pair').value=Math.min(start/advance,tree[0].length-2);
 showWindows();
}
function showRoles(){
 $('roles').replaceChildren();
 const at=row.at[winner];
 for(const [name,positions] of [['Original',row.truth],[label(winner)+' · final',at]]){
  const tr=add($('roles'),'tr','');add(tr,'th',name).scope='row';
  positions.forEach((k,i)=>{
   const el=add(tr,'td',row.words[k],k===row.truth[i]?'':'bad');
   add(el,'small','#'+(k+1));
  });
 }
 const exact=at.every((k,i)=>k===row.truth[i]);
 const text=at.every((k,i)=>row.words[k]===row.words[row.truth[i]]);
 $('status').className=exact?'good':'';
 $('status').textContent=exact?'All three words came from the right positions.':text?
 'The words match, but at least one came from the wrong position.':'The winning window missed at least one role.';
}
function showGroups(){
 const groups=tree[level],first=+$('parents').value;
 const shown=groups.slice(first,first+2);
 $('groups').replaceChildren();
 shown.forEach((g,j)=>{
  const box=add($('groups'),'div','','parent');
  add(box,'b','Group '+(first+j+1)+' keeps '+label(g.win));
  g.children.forEach((child,i)=>{
   const id=level===1?label(child.win):'L'+(level-1)+' group '+(g.start+i+1)+' · '+label(child.win);
   const b=add(box,'button','');add(b,'span',id);
   b.onclick=()=>{focusWindow(child.win);$('pair').focus();$('controls').scrollIntoView({block:'center'})};
   if(g.best===child)b.classList.add('kept');
   if(shown.length===2&&shown[1-j].children.includes(child))b.classList.add('shared');
   add(b,'small',row.at[child.win].map(k=>row.words[k]).join(' · '));
   add(b,'small',(g.best===child?'Winner · ':'Score ')+row.scores[child.win].toFixed(3));
  });
 });
}
function showLevel(n){
 level=n;
 $('levels').replaceChildren();
 add($('levels'),'span',tree[0].length+' windows');
 for(let j=1;j<tree.length;j++){
  add($('levels'),'span','→');
  button($('levels'),'Level '+j+' · '+tree[j].length,()=>showLevel(j),n===j);
 }
 const here=tree[n];
 pickPair($('parents'),here.length,here.findIndex(g=>g.win===winner),'Group');
 $('parents').disabled=here.length===1;
 showGroups();
}
function update(){
 row=find(+$('example').value,shift);
 tree=build(step);winner=tree.at(-1)[0].win;
 const alternate=build(6-step);
 if(winner!==alternate.at(-1)[0].win)throw Error('Different roots for the same windows');
 mark('strides',advance);mark('steps',step);mark('shifts',shift);
 pickPair($('pair'),tree[0].length,Math.floor((24-shift)/advance),'Window');
 showWindows();showRoles();showLevel(Math.min(level,tree.length-1));
 const work=tree.slice(1).reduce((n,groups)=>n+groups.length,0);
 const reads=levels=>levels.slice(1).flat().reduce((n,g)=>n+g.children.length,0);
 $('cost').textContent=work+' parent groups across '+(tree.length-1)+' levels';
 $('summary').textContent='Both settings keep '+label(winner)+'. Advancing by '+step+' reads '+reads(tree)+' child summaries across all levels, compared with '+reads(alternate)+' when advancing by '+(6-step)+'. Repeating a child cannot change the highest score or recover a discarded word.';
 $('count').hidden=!counts;
 if(counts){
  const n=counts[advance][shift];
  $('count').textContent='All three words came from the right positions in '+number(n)+' of 10,240 passages ('+rate(n)+') at this shift and advance.';
  for(const b of $('rates').querySelectorAll('button'))b.setAttribute('aria-pressed',String(b.value===advance+'-'+shift));
 }
}
controls('strides',strides,n=>advance=n);
controls('steps',[4,2],n=>step=n);
controls('shifts',shifts,n=>shift=n);
for(const t of shifts){
 const text=find(t,0).words.slice(24,32).join(' ').replace(' .','.');
 $('example').add(new Option(text,t));
}
$('example').onchange=update;$('pair').onchange=showWindows;$('parents').onchange=showGroups;
$('home').onclick=()=>focusWindow(winner);
$('focus').onclick=()=>focusWindow(Math.floor((24-shift)/advance)*advance);
$('totals').hidden=!counts;
if(counts){
 const h=add($('rates'),'tr','');add(h,'th','Advance');
 for(const s of shifts)add(h,'th','Shift '+s);
 for(const a of strides){
  const tr=add($('rates'),'tr','');add(tr,'th',a);
  for(const s of shifts){
   const n=counts[a][s];
   const b=button(add(tr,'td',''),rate(n),()=>{advance=a;shift=s;update();$('samples').scrollIntoView()});
   b.value=a+'-'+s;
   add(b,'small',number(n));
  }
 }
}
update();
</script>
</html>'''


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_json', type=Path)
    parser.add_argument('output_html', type=Path)
    args = parser.parse_args()
    data = json.loads(args.input_json.read_text(encoding='utf-8'))
    check(data)
    safe = json.dumps(data, ensure_ascii=True, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    args.output_html.write_text(PAGE.replace('__DATA__', safe), encoding='utf-8')
