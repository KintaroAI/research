"""F104. Read the matched Shakespeare samples and inspect the parent controls offline."""
import json
import sys
from pathlib import Path


def page(folder):
    def load(name):
        return json.loads((folder / (name + '.json')).read_text())

    writing = load('writing')
    samples = {k: v['text'] for k, v in writing['arms'].items()}
    samples['real'] = writing['real']
    prompts = writing['prompts']
    assert len(prompts) == 100 and all(len(p) == 128 for p in prompts)
    assert all(len(a) == 100 and all(len(s) == 128 for s in a) for a in samples.values())
    summary = load('summary')
    stats = summary['arms']
    metrics = load('metrics')['arms']
    grades = load('ratings') if (folder / 'ratings.json').exists() else {}
    for k in samples:
        assert k in metrics
        if k not in ('real', 'calibrated'):
            assert k in stats
        if grades:
            assert len(grades['by_prompt'][k]) == len(prompts)
    probe = load('history') if (folder / 'history.json').exists() else {}
    data = dict(probe=probe, prompts=prompts, samples=samples, stats=stats, metrics=metrics,
                loss_deltas=summary.get('contrasts', {}), ratings=grades.get('arms', {}), marks=grades.get('by_prompt', {}),
                contrasts=grades.get('contrasts', {}))
    payload = json.dumps(data, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    (folder / 'comparison.html').write_text(HTML.replace('@@PAYLOAD@@', payload))


HTML = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>F104 · Can two writers use a frozen parent’s hidden state?</title>
<style>
*{box-sizing:border-box}
:root{--ink:#212737;--slate:#555f6c;--cream:#f6f4ec;--paper:#fffefa;--line:#cccabb;--teal:#006b63;--rust:#9b421c}
body{background:var(--cream);color:var(--ink);font:15px/1.42 system-ui,sans-serif;margin:0}
main{width:min(1080px,94%);margin:20px auto 48px}
p{margin:6px 0 11px}
nav,.controls,.row,.options,.badges,.tabs{display:flex;flex-wrap:wrap;align-items:center;gap:8px}
nav{border-block:1px solid;justify-content:space-between;padding:7px 0}
a{color:inherit;font-weight:650;text-decoration:none}
a:hover{text-decoration:underline}
.tag{color:var(--rust);text-transform:uppercase;font:bold 12px/1.5 ui-monospace,monospace;letter-spacing:.115em}
h1,h2{font:normal clamp(32px,4.55vw,51px)/1.1 Georgia,serif;margin:18px 0 8px;letter-spacing:-.02em}
h2{font-size:31px;margin-top:21px}
h3{font-size:16px;margin:0}
button,select{font:inherit;color:var(--ink);background:var(--paper);cursor:pointer;min-height:33px;padding:4px 10px;
 border:1px solid var(--line);border-radius:6px;font-weight:590;max-width:100%}
button:hover,select:hover{border-color:var(--teal);background:#f0faf8}
:focus-visible{outline:3px solid #ce851b;outline-offset:2px}
button:disabled{cursor:default;opacity:.5}
.controls{background:var(--ink);color:white;border-radius:10px 10px 0 0;padding:10px 14px}
.controls label{display:flex;align-items:center;gap:8px;font-weight:620;max-width:100%}
.controls label:last-child{margin-left:auto}
#passage{background:var(--paper);padding:13px 18px;border:1px solid var(--line);border-radius:0 0 10px 10px}
#context{display:grid;grid-template-columns:1fr 1fr;gap:22px}
pre{margin:5px 0 0;white-space:pre-wrap;overflow-wrap:anywhere;font:19px/1.3 Georgia,serif}
summary{cursor:pointer;font-size:14px;color:var(--rust);font-weight:640}
.cards{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:13px;margin-top:13px}
article{display:flex;flex-direction:column;align-items:stretch;border:1px solid var(--line);border-radius:10px;
 background:var(--paper);padding:14px 16px 12px;border-top:4px solid var(--color)}
article:first-child{--color:var(--teal)}article:nth-child(2){--color:var(--rust)}
article select{font-size:17px;color:var(--color);padding-left:5px;min-width:0}
article pre{margin:11px 0;flex:1}
.badges{border-top:1px solid #e1dfd7;padding-top:10px;gap:5px;font-size:12px;font-weight:600}
.badges span{padding:2px 6px;border-radius:4px;background:#f1efe9;color:#5f636a}
.badges span.yes{color:#004d45;background:#d8efeb}
.row{justify-content:space-between;margin:10px 0}
#verdict,.note{color:var(--slate);font-size:14px}
#verdict{flex:1;min-width:min(290px,100%)}
#matrix{display:grid;grid-template-columns:repeat(50,minmax(0,1fr));gap:3px;margin:7px 0}
#matrix button{display:grid;gap:1px;padding:1px;min-height:24px;border:0;background:transparent}
#matrix span{background:#d9d8d0;border-radius:2px}
#matrix button:hover,#matrix [aria-current="true"]{outline:2px solid var(--ink)}
#matrix .top{background:var(--teal)}#matrix .bottom{background:var(--rust)}
section{margin-top:18px}
.tabs{gap:5px}
.tabs button{border-radius:5px;font-size:14px}
.tabs button[aria-pressed="true"]{background:var(--ink);color:white;border-color:var(--ink)}
.results{padding:12px 15px;border-radius:9px;background:var(--paper);border:1px solid var(--line);margin-top:7px}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:7px 10px;border-bottom:1px solid #e9e7de;white-space:nowrap}
th{font-size:12px;color:var(--slate);font-weight:630}
th:first-child,td:first-child{text-align:left;padding-left:6px}
td button{background:none;padding:2px 5px;border:0;min-height:27px;font-weight:600}
tr.a{background:#e7f5f2}tr.b{background:#fbede5}tr.a button{color:var(--teal)}tr.b button{color:var(--rust)}
.scale{position:relative;height:18px;min-width:210px;display:block;background:#f2f0e8;border-radius:3px}
.scale b,.scale i{position:absolute;display:block;top:0;height:100%}
.scale .zero{border-left:1px solid var(--ink);left:50%}
.scale .target{border-left:1px dashed var(--teal)}
.scale .bar{height:3px;top:8px;background:currentColor}
.scale .dot{height:9px;width:9px;top:5px;border-radius:50%;transform:translateX(-50%);background:currentColor}
.compare th:nth-child(2),.compare td:nth-child(2){text-align:left}
.up{color:var(--rust)}.down{color:var(--teal)}
footer{margin-top:18px;border-top:1px solid var(--line);padding-top:8px}
@media(max-width:790px){
 .controls label:last-child{margin:0;flex-basis:100%}
 #context,.cards{grid-template-columns:minmax(0,1fr);gap:11px}
 .controls,.results,article,#passage{padding:10px}
 .controls label{font-size:14px;min-width:0}
 select,article select{font-size:14px;min-width:0}
 #matrix{grid-template-columns:repeat(25,minmax(0,1fr))}
 pre{font-size:17px}
 .tabs button{font-size:13px;padding:4px 7px}
 th,td{padding:6px}
}
@media(max-width:410px){.controls{gap:5px}.controls label{font-size:13px}.controls select{padding:4px;font-size:13px}}
</style>
<main>
<nav><span class="tag">F104 &nbsp;/&nbsp; Tiny Shakespeare</span><a href="#results">Scores ↓</a></nav>
<h1>Can two writers use a parent’s knowledge?</h1>
<p>Each pair averages two forecasts. Compare what the children write when they receive the frozen parent’s hidden state, a signal from their own first layer, or no extra input.</p>
<div class="controls" id="controls">
 <button id="prev" aria-label="Previous prompt">←</button>
 <label>Prompt <select id="prompt"></select></label>
 <button id="next" aria-label="Next prompt">→</button>
 <label>Compare <select id="preset"></select></label>
</div>
<div id="passage"><div id="context">
 <div><div class="tag">Shared prompt</div><pre id="source"></pre></div>
 <details><summary>Read Shakespeare’s next 128 characters</summary><pre id="ending"></pre></details>
</div></div>
<div class="cards" id="cards"></div>
<div class="row">
 <span id="verdict"></span>
 <button id="jump">Next difference in meaning →</button>
 <button id="swap">Swap</button>
</div>
<div id="scan">
 <div class="note">One tile per prompt. A colored half marks an understandable thought in the first (teal, upper) or second (rust, lower) passage. Select a tile to read that pair.</div>
 <div id="matrix"></div>
</div>
<section id="results">
<h2>All comparisons</h2>
<div class="tabs" id="tabs"></div>
<div class="results">
<p id="explain" class="note"></p>
<div class="scroll"><table><thead><tr id="head"></tr></thead><tbody id="rows"></tbody></table></div>
<p class="note" id="hint"></p>
</div>
</section>
<footer class="note">One training seed · 100 shared prompts · 128 new characters each. Competitive assignment uses the earlier winners recorded in F103. Random assignment preserves the number of training passages per writer in each batch.</footer>
</main>
<script>
const {probe,prompts,samples,stats,metrics,ratings,marks,contrasts,loss_deltas}=@@PAYLOAD@@;
const $=id=>document.getElementById(id),ready=Boolean(marks.real);
const names={
 solo:'Single',calibrated:'Single · calibrated',
 compete:'Competitive · no link',random:'Random · no link',
 compete_self:'Competitive · own state',random_self:'Random · own state',
 compete_parent:'Competitive · parent',random_parent:'Random · parent',real:'Shakespeare'};
const ids=Object.keys(names);
const pairs=[
 ['Parent vs own state','compete_parent','compete_self'],
 ['Parent vs no link','compete_parent','compete'],
 ['Competitive vs random','compete','random'],
 ['Average vs calibrated single','compete','calibrated'],
 ['With parent, change assignment','compete_parent','random_parent'],
 ['Random, parent vs own state','random_parent','random_self'],
 ['Single vs calibrated','solo','calibrated'],
 ['Parent vs Shakespeare','compete_parent','real']
];
const panelNames=['Grammar','Meaning','Relevance','Continuity'];
const current=()=>Number($('prompt').value);
const val=(n,d=5)=>n==null?'—':n.toFixed(d);
const pct=n=>n==null?'—':(n*100).toFixed(1)+'%';
const sign=(n,d)=>n==null?'—':(n>0?'+':'')+n.toFixed(d);
function make(tag,parent,text,style){
 const e=document.createElement(tag); if(text!=null)e.textContent=text;
 if(style)e.className=style; parent.append(e);return e;
}
for(let i=0;i<prompts.length;i++)$('prompt').add(new Option((i+1)+' / '+prompts.length,i));
const cards=[0,1].map(j=>{
 const card=make('article',$('cards')),menu=make('select',card);
 menu.setAttribute('aria-label',j?'Second version':'First version');
 for(const id of ids)menu.add(new Option(names[id],id));
 menu.value=pairs[0][j+1];menu.onchange=show;
 return {menu,sample:make('pre',card),rating:make('div',card,null,'badges')};
});
pairs.forEach(([name],i)=>$('preset').add(new Option(name,i)));
$('preset').add(new Option('Custom pair','-1'));$('preset').lastElementChild.disabled=true;
$('preset').onchange=()=>{
 const [,x,y]=pairs[Number($('preset').value)];
 cards[0].menu.value=x;cards[1].menu.value=y;show();
};
function move(k){$('prompt').value=(k+prompts.length)%prompts.length;show();}
$('prev').onclick=()=>move(current()-1);$('next').onclick=()=>move(current()+1);
$('prompt').onchange=show;
$('swap').onclick=()=>{
 const [a,b]=cards;[a.menu.value,b.menu.value]=[b.menu.value,a.menu.value];show();
};
const selection=()=>cards.map(c=>c.menu.value);
const tiles=[];
if(ready){
 for(let i=0;i<prompts.length;i++){
  const btn=make('button',$('matrix'));
  btn.onclick=()=>move(i);tiles.push([btn,make('span',btn),make('span',btn)]);
 }
}else{$('jump').hidden=$('scan').hidden=true;}
function show(){
 const k=current(), [a,b]=selection();
 $('preset').value=pairs.findIndex(([,x,y])=>x===a&&y===b);
 $('source').textContent=prompts[k];$('ending').textContent=samples.real[k];
 for(const c of cards){
  const id=c.menu.value;
  c.sample.textContent=samples[id][k];c.rating.replaceChildren();
  if(ready){
   marks[id][k].forEach((yes,i)=>make('span',c.rating,(yes?'✓ ':'· ')+panelNames[i],yes?'yes':''));
  }else c.rating.textContent='128 characters';
 }
 const contrast=contrasts[a]?.[b]?.meaning;
 $('verdict').textContent=contrast?
  'Understandable thought in '+pct(ratings[a].meaning)+' vs '+pct(ratings[b].meaning)+
  ' of passages. First minus second, '+sign(100*contrast[0],0)+' percentage points (95% interval '+
  sign(100*contrast[1],1)+' to '+sign(100*contrast[2],1)+').':
  ready?'A check marks a criterion met in the masked reading.':'Writing samples are available. Masked ratings are pending.';
 if(ready){
  const different=[];
  tiles.forEach(([btn,top,bottom],i)=>{
   const x=marks[a][i][1],y=marks[b][i][1];
   top.className=x?'top':'';bottom.className=y?'bottom':'';
   const title='Prompt '+(i+1)+' · understandable thought in '+(x&&y?'both':x?'first only':y?'second only':'neither');
   btn.title=title;btn.setAttribute('aria-label',title);btn.setAttribute('aria-current',i===k);
   if(x!==y)different.push(i);
  });
  $('jump').disabled=!different.length;
  $('jump').onclick=()=>move(different.find(i=>i>k)??different[0]);
 }
 table();
}
let tab='Prediction';
const paired=!!loss_deltas['compete.raw']?.['solo.calibrated'];
const hasEarly=!!stats.solo.early;
const tabs=['Prediction',...(paired?['Paired differences']:[]),'Parent link',...(Object.keys(probe).length?['Parent history']:[]),'Individual writers',
 ...(hasEarly?['Training']:[]),'Writing',...(ready?['Blind ratings']:[])];
for(const name of tabs){
 const b=make('button',$('tabs'),name);
 b.onclick=()=>{tab=name;table()};
}
function table(){
 const [a,b]=selection();
 $('rows').closest('table').classList.toggle('compare',tab==='Paired differences');
 $('hint').textContent=tab==='Paired differences'?'Select a writer in the first column to display that pair above.':'Select a row label to display that writer in the first panel. Highlighted rows mark the two visible versions.';
 for(const button of $('tabs').children)button.setAttribute('aria-pressed',button.textContent===tab);
 $('head').replaceChildren();$('rows').replaceChildren();
 function header(note,labels){
  $('explain').textContent=note;
  for(const s of ['Writer',...labels])make('th',$('head'),s);
 }
 function line(id,values,deltas=[]){
  const row=make('tr',$('rows'),null,id===a?'a':id===b?'b':'');
  const cell=make('td',row);
  const button=make('button',cell,names[id]);
  button.onclick=()=>{cards[0].menu.value=id;show();$('controls').scrollIntoView()};
  values.forEach((v,i)=>make('td',row,v,deltas.includes(i)?(v.startsWith('+')?'up':v.startsWith('-')?'down':''):''));
 }
 const forecast=ids.filter(id=>id!=='real'&&id!=='calibrated');
 if(tab==='Prediction'){
  header('Lower loss is better. Predict each real character before seeing it, then reveal it to every writer. All scores are bits per character. Each temperature was fitted on separate development text. The Single row includes both versions of the single writer.', ['Raw loss','Calibrated loss','Temperature','Raw minus single']);
  for(const id of forecast){
   const s=stats[id];
   line(id,[val(s.raw),val(s.calibrated),val(s.temperature,4),sign(s.raw-stats.solo.raw,5)],[3]);
  }
 }else if(tab==='Paired differences'){
  header('First minus second in bits per character. Negative values favor the first writer. Dots show the mean, bars show 95% paired intervals over prompts. The solid line marks zero. The dashed line shows a gain of 0.01, the target for the main comparisons. Click a comparison to read both versions.', ['Compared with','Mean change','Lower','Upper','← First better     ·     Second better →']);
  const pairsToPlot=[
   ['compete','random'],['compete','calibrated'],['compete','solo'],
   ['compete_parent','compete_self'],['compete_parent','compete'],
   ['random_parent','random_self'],['random_parent','random'],
   ['compete_parent','random_parent']
  ];
  const keyOf=k=>k==='calibrated'?'solo.calibrated':k+'.raw';
  const data=pairsToPlot.map(([x,y])=>[x,y,loss_deltas[keyOf(x)][keyOf(y)]]);
  const span=1.12*Math.max(.01,...data.flatMap(([,,range])=>range.map(Math.abs)));
  const pctOf=v=>(50+50*v/span)+'%';
  for(const [x,y,[d,l,h]] of data){
   line(x,[names[y],sign(d,5),sign(l,5),sign(h,5),''],[1]);
   const row=$('rows').lastElementChild;
   row.className=x===a&&y===b?'a':'';
   row.querySelector('button').onclick=()=>{
    cards[0].menu.value=x;cards[1].menu.value=y;show();$('controls').scrollIntoView();
   };
   const scale=make('span',row.lastElementChild,null,'scale '+(d<0?'down':'up'));
   make('b',scale,null,'zero');
   make('b',scale,null,'target').style.left=pctOf(-.01);
   const bar=make('i',scale,null,'bar');
   bar.style.left=pctOf(l);bar.style.width=(50*(h-l)/span)+'%';
   make('i',scale,null,'dot').style.left=pctOf(d);
  }
 }else if(tab==='Parent link'){
  header('Compare each linked pair with its own training schedule without a link. Muted removes the added signal at test time. Wrong passage substitutes a parent signal from another prompt. Dashes indicate untested conditions. Positive changes mean higher loss. All losses are in bits per character.', ['Raw loss','Minus no link','Muted loss','Wrong passage','Minus own state']);
  for(const id of forecast.filter(k=>k.includes('_'))){
   const s=stats[id],family=id.split('_')[0];
   line(id,[val(s.raw),sign(s.raw-stats[family].raw,5),val(s.muted),val(s.wrong),
     id.endsWith('_parent')?sign(s.raw-stats[family+'_self'].raw,5):'—'],[1,4]);
  }
 }else if(tab==='Parent history'){
  const n=[0,1,4,8,16,32,64,96,128];
  header('How much of the parent’s history must match? Each column gives the number of recent characters that match the real passage. Replace earlier characters for the parent only. Lower bits per character are better. Most of the penalty disappeared by eight matching characters.',n.map(String));
  for(const id of ['compete_parent','random_parent']){
   line(id,n.map(k=>val(probe[id][k].bpc)));
  }
 }else if(tab==='Individual writers'){
  header('Compare the equal mixture with each child predicting alone on the same real characters. A negative difference favors the mixture. Lower bits per character are better.', ['Child 1','Child 2','Average forecast','Minus better child']);
  for(const id of forecast.slice(1)){
   const s=stats[id];
   line(id,[val(s.left),val(s.right),val(s.raw),s.left!=null&&s.right!=null?sign(s.raw-Math.min(s.left,s.right),5):'—'],[3]);
  }
 }else if(tab==='Training'){
  header('After 24 and 32 million training characters, each model predicts the final 96 characters of 384 held-out passages. These passages are separate from the 100 writing prompts. Change shows raw loss at 32M minus raw loss at 24M, in bits per character.', ['24M raw','32M raw','Change','24M calibrated','32M calibrated']);
  for(const id of forecast){
   const s=stats[id];
   line(id,[val(s.early.test),val(s.test),sign(s.test-s.early.test,5),val(s.early.test_calibrated),val(s.test_calibrated)],[2]);
  }
 }else if(tab==='Blind ratings'){
  header('Nine AI readers each saw a single continuation per prompt without the writer’s identity. Meaning requires one understandable thought. Continuity requires that an idea carries across two clauses, lines or turns. Ratings are exploratory.', ['Passages',...panelNames]);
  for(const id of ids){
   const r=ratings[id];line(id,[r.n,...panelNames.map(s=>pct(r[s.toLowerCase()]))]);
  }
 }else{
  header('Known words appear in training, ignoring case. Repeats count duplicate 12-character spans within a passage. A copy shares at least 48 consecutive characters with training. The longest match is measured in characters.', ['Known words','Repeated spans','Copies','Longest match']);
  for(const id of ids){
   const m=metrics[id];line(id,[pct(m.known_rate),pct(m.repeat_rate),pct(m.copy_rate),m.longest_copy]);
  }
 }
}
show();
</script>
</html>
"""


if __name__ == '__main__':
    page(Path(sys.argv[1]))
