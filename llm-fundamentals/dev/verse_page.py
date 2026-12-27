"""F103. Inspect generated text and its routing trace without a server."""
import json
from pathlib import Path
import sys


def page(folder):
    def load(name):
        return json.loads((folder / (name + '.json')).read_text())

    writing = load('writing')
    metrics = load('metrics')['arms']
    sizes = load('size')
    ratings = load('ratings')['arms'] if (folder / 'ratings.json').exists() else {}
    matched = load('match')['correct'] if (folder / 'match.json').exists() else {}
    prompts = writing['prompts']
    assert len(prompts) == len(writing['real']) == 100
    assert all(len(s) == 128 for s in prompts + writing['real'])
    for key, arm in writing['arms'].items():
        assert len(arm['text']) == len(arm['routes']) == len(prompts)
        interval = arm['interval'] or 128
        switches = 0
        for words, trace in zip(arm['text'], arm['routes']):
            assert len(words) == len(trace) == 128
            assert all(0 <= i <= 3 for i in trace)
            changes = [i for i in range(1, 128) if trace[i] != trace[i - 1]]
            assert all(i % interval == 0 for i in changes)
            switches += len(changes)
        assert switches == metrics[key]['switches'], key

    # No external fonts, network requests, or fetch() calls from file:// URLs.
    data = dict(**writing, sizes=sizes, metrics=metrics, ratings=ratings, matched=matched)
    encoded = json.dumps(data, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    (folder / 'comparison.html').write_text(HTML.replace('@@DATA@@', encoded))


HTML = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>F103 · Who writes the next character?</title>
<style>
*{box-sizing:border-box}
:root{--ink:#232733;--muted:#5b626d;--line:#d4d2c9;--paper:#fffef9;--red:#92342a}
body{font:15px/1.48 system-ui,sans-serif;color:var(--ink);background:#f4f2ea;
 margin:0;font-variant-numeric:tabular-nums}
main{width:min(1140px,94%);margin:24px auto 60px}
header,.sample,.key,.controls,.tabs{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header{justify-content:space-between;border-block:1px solid var(--ink);padding:8px 0}
.kicker{font:bold 12px/1.5 ui-monospace,monospace;text-transform:uppercase;letter-spacing:.12em;color:var(--red)}
header a{color:inherit;text-decoration:none;font-weight:600;font-size:14px}
h1,h2{font:normal clamp(34px,5vw,58px)/1.08 Georgia,serif;letter-spacing:-.035em;margin:20px 0 8px}
h2{font-size:clamp(26px,3vw,34px);letter-spacing:-.02em}
p{margin:6px 0 12px}
.note{font-size:14px;color:var(--muted)}
button,select{border:1px solid #b9b9b2;background:var(--paper);color:inherit;border-radius:6px;
 padding:7px 11px;font:inherit;cursor:pointer;max-width:100%;font-weight:550}
button:hover,select:hover{border-color:var(--red);color:var(--red)}
button:disabled{opacity:.55;cursor:default}
:focus-visible{outline:3px solid #b55b08;outline-offset:2px}
.controls{margin:18px 0 0;gap:8px;background:var(--ink);color:white;padding:11px 18px;border-radius:10px 10px 0 0}
.controls select,.controls button{color:var(--ink);background:#fffef8;border:0}
.controls button:hover{background:#f5e1bb}
.controls label{display:flex;align-items:center;gap:8px;font-weight:550;max-width:100%}
.controls .pair{margin-left:auto}
.sample{background:var(--paper);padding:15px 20px;gap:20px;border:1px solid var(--line);
 border-top:0;border-radius:0 0 10px 10px;align-items:baseline}
.sample>div{flex:1;min-width:min(300px,100%)}
pre{margin:8px 0 0;white-space:pre-wrap;overflow-wrap:anywhere;font:18px/1.38 Georgia,serif}
summary{color:var(--red);cursor:pointer;font-weight:600;font-size:14px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:16px 0 10px}
article,.panel{background:var(--paper);border:1px solid var(--line);padding:18px;border-radius:10px;min-width:0}
article{display:flex;flex-direction:column}
article select{width:100%;color:var(--ink);font-size:17px}
article .note{margin:7px 0}
.trace{font-size:20px;line-height:1.5;flex:1;margin:4px 0 12px;cursor:crosshair}
.trace span{color:var(--fg);background:var(--bg)}
.trace .at{outline:2px solid black}
.w0{--mark:#008578;--fg:#00594f;--bg:#d6f2e9}
.w1{--mark:#e49a30;--fg:#87390a;--bg:#ffebc7}
.w2{--mark:#39356b;--fg:#484295;--bg:#e9e6ff}
.w3{--mark:#d85674;--fg:#98204f;--bg:#ffe0e9}
.plain{--fg:var(--ink);--bg:#f0f0eb}
.bar{height:17px;display:flex;cursor:crosshair;position:relative}
.bar span{background:var(--mark,var(--fg))}
.bar i{position:absolute;bottom:-7px;border:5px solid transparent;border-bottom-color:#131313;transform:translateX(-50%)}
.key{font-size:13px;margin:13px 0 9px;gap:6px}
.key span{background:var(--bg);color:var(--fg);padding:2px 6px;border-radius:4px;font-weight:600;border-left:5px solid var(--mark,var(--fg))}
.inspect{font:14px ui-monospace,monospace;color:var(--red);min-height:20px}
#maps:empty{display:none}
#maps canvas{width:100%;display:block;cursor:crosshair;margin-top:8px;image-rendering:pixelated}
#maps .key{margin:5px 0 0}
.scrub{display:grid;grid-template-columns:auto 1fr auto;gap:16px;align-items:center;margin:0 1px}
input{accent-color:var(--red);width:100%;min-width:0;margin:0;cursor:ew-resize}
#pos{font-size:14px;font-weight:600}
#score{margin-top:32px}
.tabs{gap:6px;margin-bottom:10px}
.tabs button[aria-pressed=true]{background:var(--ink);color:white;border-color:var(--ink)}
.overflow{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{text-align:right;padding:8px 10px;border-bottom:1px solid var(--line);white-space:nowrap}
th:first-child{text-align:left}
thead th{color:var(--muted);font-size:13px}
tbody th{font-weight:550}
tbody tr.linked{background:#f4ecda}
th button{border:0;border-bottom:1px dotted currentColor;background:none;border-radius:0;text-align:left;padding:0}
#about{max-width:880px}
@media(max-width:860px){
 .grid{grid-template-columns:1fr;gap:10px}
 .controls .pair{margin-left:0}
 .sample{gap:12px}
 .controls,article,.panel,.sample{padding:12px}
}
@media(max-width:610px){
 main{margin-top:12px}
 .scrub{grid-template-columns:auto 1fr;gap:8px}
 .scrub button{grid-column:span 2}
 .controls button,.tabs button{font-size:14px;padding:7px 9px}
 .controls select{padding:6px;min-width:0}
 .trace{font-size:18px}
 article select{font-size:15px}
 th,td{padding:7px 6px}
 table{font-size:13px}
}
</style>
<main>
<header><span class="kicker">F103 &nbsp; / &nbsp; Tiny Shakespeare</span><a href="#score">All results ↓</a></header>
<h1>Who writes the next character?</h1>
<p>The router reviews the last 32 characters to pick a writer. It can keep the same writer for all 128 new characters.</p>
<div class="controls" id="controls">
<button id="prev" aria-label="Previous prompt">←</button>
<label>Prompt <select id="prompt"></select></label>
<button id="next" aria-label="Next prompt">→</button>
<button id="switched">Next prompt with a switch</button>
<label class="pair">Compare <select id="preset"></select></label>
</div>
<div class="sample">
<div><div class="kicker">Original prompt</div><pre id="source"></pre></div>
<div><details><summary>Read Shakespeare’s continuation</summary><pre id="ending"></pre></details></div>
</div>
<div class="grid" id="cards"></div>
<div class="scrub"><label for="index" id="pos"></label>
<input id="index" type="range" min="1" max="128" step="1" value="1" aria-label="Inspect a generated character">
<button id="jump">Next switch →</button></div>
<p class="note" id="details"></p>
<section id="score">
<h2>Comparisons</h2>
<div class="tabs" id="tabs"></div>
<div class="panel">
<p id="about" class="note"></p>
<div id="maps" class="grid"></div>
<div class="overflow"><table><thead id="head"></thead><tbody id="rows"></tbody></table></div>
<p class="note">Select a row label to put that model on the left. Highlighted rows are in view.</p>
</div>
</section>
</main>
<script>
const data=@@DATA@@;
const {prompts,real,arms,sizes,metrics,ratings,matched}=data;
const $=id=>document.getElementById(id), pct=x=>x==null?'—':(100*x).toFixed(1)+'%',
 num=x=>x==null?'—':x.toLocaleString('en-US'), bpc=x=>x==null?'—':x.toFixed(4);
function node(tag,parent,text,cl){
 const e=document.createElement(tag);
 if(cl)e.className=cl;
 if(text!=null)e.textContent=text;
 parent.append(e);
 return e;
}
const modes={fixed:'Fixed winner','1':'Every character','16':'Every 16 characters',
 mix:'Equal mix of two',shuffle:'Shuffled winners'};
function label(k){
 if(k==='real')return 'Shakespeare';
 const solo=k.match(/^(solo|init)(\d+)$/);
 if(solo){
  const w=solo[2],t=solo[1]==='solo'&&['48','136'].includes(w)?32:16;
  return 'Single · '+num(sizes[w].parameter_count)+' weights · '+t+'M';
 }
 const [group,mode]=k.split('.');
 const name={tree:'Tree',flat:'Flat',pair:'Pair'}[group]||group;
 return name+' · '+(modes[mode]||((mode||'').startsWith('leaf')?'Leaf '+mode.slice(4)+' alone':mode));
}
const ordered=[...new Set(['tree.1','tree.16','tree.fixed','tree.mix','tree.shuffle','flat.1','pair.1',
 'solo48','solo136',...Object.keys(arms)])].filter(k=>arms[k]);
const presets=[
 ['1 vs 16 characters','tree.1','tree.16'],['1 vs fixed','tree.1','tree.fixed'],
 ['Winner vs mix','tree.1','tree.mix'],['Tree vs flat','tree.1','flat.1'],
 ['Tree vs single','tree.1','solo48'],['Tree vs shuffled','tree.1','tree.shuffle']
].filter(([,a,b])=>arms[a]&&arms[b]);
const cards=[];
for(let i=0;i<2;i++){
 const c=node('article',$('cards')),s=node('select',c);
 s.setAttribute('aria-label',i?'Right model':'Left model');
 for(const name of ordered)s.add(new Option(label(name),name));
 s.value=presets[0][1+i];
 const card={s,stat:node('div',c,null,'note'),text:node('pre',c,null,'trace'),
  bar:node('div',c,null,'bar'),key:node('div',c,null,'key'),focus:node('div',c,null,'inspect')};
 s.onchange=render;
 card.text.onclick=e=>{if(e.target.dataset.pos)inspect(Number(e.target.dataset.pos))};
 card.bar.onclick=e=>{
  const b=card.bar.getBoundingClientRect();
  inspect(Math.max(1,Math.min(128,1+Math.floor(128*(e.clientX-b.left)/b.width))));
 };
 cards.push(card);
}
prompts.forEach((_,i)=>$('prompt').add(new Option((i+1)+' / '+prompts.length,i)));
presets.forEach(([label],i)=>$('preset').add(new Option(label,i)));
$('preset').add(new Option('Custom',''));
$('preset').lastElementChild.disabled=true;
$('preset').onchange=()=>{
 const p=presets[$('preset').value];
 if(!p)return;
 cards.forEach((c,i)=>c.s.value=p[i+1]);render();
};
const current=()=>Number($('prompt').value);
const changes=r=>r.flatMap((v,i)=>i&&v!==r[i-1]?[i+1]:[]);
const allChanges=i=>[...new Set(cards.flatMap(c=>changes(arms[c.s.value].routes[i])))].sort((a,b)=>a-b);
function move(d){$('prompt').value=(current()+d+prompts.length)%prompts.length;render()}
$('prompt').onchange=render;
$('prev').onclick=()=>move(-1);
$('next').onclick=()=>move(1);
$('switched').onclick=()=>{
 for(let d=1;d<=prompts.length;d++){
  const p=allChanges((current()+d)%prompts.length);
  if(p.length){move(d);inspect(p[0]);return}
 }
};
$('index').oninput=()=>inspect(Number($('index').value));
$('jump').onclick=()=>{
 const p=allChanges(current());
 inspect(p.find(x=>x>Number($('index').value))||p[0]||1);
};
function inspect(x){
 $('index').value=x;
 $('pos').textContent='Character '+x+' / 128';
 for(const c of cards){
  c.text.querySelector('.at')?.classList.remove('at');
  const t=c.text.children[x-1];
  t.classList.add('at');
  c.cursor.style.left=(x-.5)/128*100+'%';
  const symbol={' ':'space','\n':'line break'}[t.textContent]||'“'+t.textContent+'”';
  c.focus.textContent=symbol+' · '+t.title;
 }
}
function drawCard(c,i){
 const key=c.s.value, a=arms[key], r=a.routes[i], n=changes(r).length;
 const solo=/^(solo|init)/.test(key), leaf=key.match(/leaf(\d+)/);
 const writer=j=>solo?'Single':(key.endsWith('.mix')?'Lead ':'Leaf ')+(leaf?leaf[1]:j);
 const color=j=>solo?'plain':'w'+(leaf?leaf[1]:j);
 c.stat.textContent=a.interval?num(n)+' switch'+(n===1?'':'es')+' in '+Math.floor(127/a.interval)+' opportunities':
  solo||leaf?'One model wrote the whole passage.':'One winner selected from the prompt.';
 c.text.replaceChildren();c.key.replaceChildren();c.bar.replaceChildren();
 for(let t=0;t<128;t++){
  const j=r[t],span=node('span',c.text,a.text[i][t],color(j));
  span.dataset.pos=t+1;
  span.title=writer(j)+(a.secondary?' + '+a.secondary[i][t]:'')+' · '+(t===0?'start':r[t-1]!==j?'switch':a.interval&&t%a.interval===0?'same winner':'held');
 }
 let start=0;
 for(const end of [...changes(r).map(x=>x-1),128]){
  const piece=node('span',c.bar,null,color(r[start]));
  piece.style.width=(end-start)/128*100+'%';
  piece.title=writer(r[start])+' · characters '+(start+1)+'–'+end;
  start=end;
 }
 c.cursor=node('i',c.bar);
 for(const j of [...new Set(r)].sort())node('span',c.key,writer(j)+' · '+r.filter(v=>v===j).length,color(j));
}
let tab='Switches';
function render(){
 const i=current(),both=cards.map(c=>c.s.value),p=presets.findIndex(([,a,b])=>a===both[0]&&b===both[1]);
 $('preset').value=p<0?'':String(p);
 $('source').textContent=prompts[i];
 $('ending').textContent=real[i];
 cards.forEach(c=>drawCard(c,i));
 $('jump').disabled=!allChanges(i).length;
 $('switched').disabled=!prompts.some((_,j)=>allChanges(j).length);
 $('details').textContent='Colors mark the leading leaf within each model. Counts include spaces and line breaks. Select a letter or use the slider to inspect a decision.'+
 (both.some(x=>x.endsWith('.mix'))?' The mix averages two distributions. Its colors track the top-ranked leaf. Inspect a character to see both.':'')+
 (both.some(x=>x.endsWith('.shuffle'))?' Shuffled follows a different prompt’s recorded schedule.':'');
 inspect(1);table();
}
function mapTrace(k){
 const a=arms[k],solo=/^(solo|init)/.test(k),leaf=k.match(/leaf(\d+)/);
 const box=node('div',$('maps'));
 node('strong',box,label(k));
 const map=node('canvas',box),legend=node('div',box,null,'key');
 map.width=128*4;map.height=prompts.length*3;
 const ctx=map.getContext('2d'), colors={};
 const names=Object.entries(metrics[k].counts);
 for(const [j,count] of names){
  const id=leaf?leaf[1]:j, who=solo?'Single':'Leaf '+id;
  const item=node('span',legend,who+' · '+pct(count/(128*prompts.length)),solo?'plain':'w'+id);
  colors[j]=getComputedStyle(item).borderLeftColor;
 }
 a.routes.forEach((row,i)=>row.forEach((j,t)=>{
  ctx.fillStyle=colors[j];
  ctx.fillRect(4*t,i*3,4,3);
 }));
 ctx.strokeStyle='#fff';
 ctx.strokeRect(.5,3*current()+.5,map.width-1,2);
 const locate=e=>{
  const r=map.getBoundingClientRect();
  return [Math.min(99,Math.floor((e.clientY-r.top)*100/r.height)),
          Math.min(127,Math.floor((e.clientX-r.left)*128/r.width))];
 };
 map.onmousemove=e=>{
  const [i,t]=locate(e);
  map.title='Prompt '+(1+i)+' · character '+(1+t)+' · '+(solo?'single model':'leaf '+(leaf?leaf[1]:a.routes[i][t]));
 };
 map.onclick=e=>{
  const [i,t]=locate(e);
  move(i-current());inspect(t+1);$('controls').scrollIntoView();
 };
}
function table(){
 const keys=[...ordered,'real'], rows=$('rows'), head=$('head');
 rows.replaceChildren();head.replaceChildren();$('maps').replaceChildren();
 for(const b of $('tabs').children)b.setAttribute('aria-pressed',b.textContent===tab);
 function columns(about,names){
  $('about').textContent=about;
  const tr=node('tr',head);
  for(const name of ['Model',...names])node('th',tr,name).scope='col';
 }
 function line(k,vals){
  const tr=node('tr',rows),title=node('th',tr);
  title.scope='row';
  if(k==='real')title.textContent=label(k);
  else{
   if(cards.some(c=>c.s.value===k))tr.className='linked';
   node('button',title,label(k)).onclick=()=>{cards[0].s.value=k;render();$('controls').scrollIntoView()};
  }
  for(const v of vals)node('td',tr,v);
 }
 if(tab==='Switches'){
  columns('Each row shows one prompt, with all 128 new characters from left to right. Click a row to read the passage. White outlines mark the selected row. A run ends at a switch or at the end of a passage. Mix tracks the leading leaf. Shuffled replays another schedule. Run lengths count characters. The last column uses the real continuations.',
   ['Changes','Opportunities','Change rate','Prompts switched','Mean run','Median run','Changes on real text']);
  cards.forEach(c=>mapTrace(c.s.value));
  for(const k of ordered){
   const m=metrics[k];if(!m.interval)continue;
   line(k,[num(m.switches),num(m.opportunities),pct(m.switch_rate),pct(m.switched_rate),
    m.mean_run.toFixed(1),num(m.median_run),num(arms[k].real_changes)]);
  }
 }else if(tab==='Writing'){
  columns('Lower loss is better. Rolling loss in bits per character uses the real history across 100 prompts. Other columns describe sampled text. Known words appeared in training. Repeats count duplicate 12-character spans within a passage. A copy includes a training match of at least 48 characters.',
   ['Rolling loss','Known words','Repeated spans','Copies','Longest match']);
  for(const k of keys){
   const m=metrics[k];
   line(k,[bpc(arms[k]?.rolling_bpc),pct(m.known_rate),pct(m.repeat_rate),pct(m.copy_rate),num(m.longest_copy)]);
  }
 }else if(tab==='Blind ratings'){
  columns('Exploratory model judgments with system names hidden. Meaning requires one understandable thought. Repeated prompts compromised the original matching question. The last column shows a separate check with fresh readers who saw each prompt once. They paired two endings with two prompts in 50 trials per system. Chance is 25 correct.',
   ['Passages','Grammar','Meaning','Relevance','Continuity','Fresh matches / 50']);
  for(const k of keys){
   const m=ratings[k];if(!m)continue;
   line(k,[m.n,...['grammar','meaning','relevance','continuity'].map(x=>pct(m[x])),matched[k]??'—']);
  }
 }else{
  columns('Single models at four training budgets. Lower test loss in bits per character is better. Select a model to read its 16M sample.',
   ['Width','2M','4M','8M','16M']);
  for(const [w,m] of Object.entries(sizes))line(arms['init'+w]?'init'+w:'solo'+w,[w,...m.bpc.map(bpc)]);
 }
}
for(const name of ['Switches','Writing',...(Object.keys(ratings).length?['Blind ratings']:[]),'Size sweep']){
 node('button',$('tabs'),name).onclick=()=>{tab=name;table()};
}
render();
</script></html>
"""


if __name__ == '__main__':
    page(Path(sys.argv[1]))
