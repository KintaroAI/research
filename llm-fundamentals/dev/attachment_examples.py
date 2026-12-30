"""F368. Self-contained comparisons with blind choice and role/order switches."""
import json
import numpy as np

from attachment_panel import WORDS

PAGE="""<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>F368 · Who did what?</title>
<style>
:root{font:17px/1.48 system-ui,sans-serif;background:#eef1ed;color:#1e3440}
body{max-width:67rem;margin:auto;padding:1.6rem}
h1{font-size:2.6rem;margin:.3rem 0;line-height:1.1;letter-spacing:-.04em}
p{max-width:72ch;margin:.45rem 0 1.25rem}
.eyebrow,small{font-size:.78rem;font-weight:700;letter-spacing:.06em;text-transform:uppercase;color:#475f67}
.actions,.controls,nav{display:flex;flex-wrap:wrap;align-items:center;gap:.55rem}
nav{justify-content:space-between}
select,button{font:inherit;font-size:.93rem;color:inherit;background:#fff;border:1px solid #aebbb8;
 border-radius:8px;padding:.4rem .75rem;max-width:100%;cursor:pointer}
button:hover,select:hover{border-color:#135953;background:#e5f3ed}
button:focus-visible,select:focus-visible{outline:3px solid #e29131}
.controls{padding:.7rem 0}
#status{font-variant-numeric:tabular-nums}
#original,.card,section{background:#fff;padding:1rem 1.2rem;border:1px solid #cdd5d0;border-radius:12px}
#original{margin:.7rem 0;background:#fdfbf4}
.text{font:1.35rem/1.5 Georgia,serif;margin-top:.5rem}
.name0{color:#035f63}.name1{color:#89401e}mark{background:#ffeaab;color:#142536;border-radius:2px}
.options{display:grid;grid-template-columns:1fr 1fr;gap:.65rem}
.card{text-align:left;display:block;border:2px solid #cdd5d0}
.card.yes{border-color:#187355;background:#edfff4}.card.no{border-color:#c9d4d4;background:#fafafa}
.badge{font:600 .88rem/1.4 system-ui;min-height:1.35em;margin-top:.7rem}
#reveal{background:#124a4c;color:white}#actions{margin:.9rem 0}
#feedback{font-weight:650;min-height:1.4em}
section{margin-top:1rem}summary{cursor:pointer;font-weight:650;margin-top:.75rem}
.overflow{overflow-x:auto}table{border-collapse:collapse;min-width:620px;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:.45rem;border-bottom:1px solid #dce3df}th:first-child,td:first-child{text-align:left}
tr.active{background:#e1f4ed}a{color:#165766}#aggregate{font-weight:bold;margin:.55rem 0}
@media(max-width:660px){body{padding:.85rem}.options{grid-template-columns:1fr}.text{font-size:1.16rem}
 #original,.card,section{padding:.8rem}h1{font-size:2.1rem}button,select{font-size:.87rem}}
</style>
<body>
<nav><span class="eyebrow">F368 · Tree memory</span>
<span><a href="verified.json">Scores</a> · <a href="inputs.npz">Token arrays</a></span></nav>
<h1>Who did what?</h1>
<p>Both choices have exactly the same words. Pick the one where each person
is linked to the same meaning of the highlighted noun as in the reference.
The sentences may change order.</p>
<div class="controls">
<select id="word" aria-label="Target word"></select>
<button id="back">Previous</button><span id="status"></span><button id="next">Next</button>
<button id="reverse">Reverse both options</button><button id="actors">Swap reference names</button>
<button id="reference">Reverse reference</button>
</div>
<div id="original"><small>Reference</small><div class="text" id="question"></div></div>
<div class="options">
<button class="card" id="left"><small>Option A</small><div class="text"></div><div class="badge"></div></button>
<button class="card" id="right"><small>Option B</small><div class="text"></div><div class="badge"></div></button>
</div>
<div class="actions" id="actions">
<button id="reveal">Show answer</button>
<label>Compare <select id="method"></select></label>
</div>
<div id="feedback" aria-live="polite"></div>
<section>
<small>All 512 decisions</small><div id="aggregate"></div><div id="hint"></div>
<details><summary>All methods and orders</summary><div class="overflow">
<table><thead><tr><th>Reading</th><th>Overall</th><th>Aligned</th><th>Reversed</th>
<th>Words above chance</th></tr></thead><tbody id="matrix"></tbody></table></div></details>
<details><summary>What is controlled?</summary>
<p>Each sentence has eight subwords. Each of the two people gets one use
of the same noun. Each lookup has two choices that differ only in the names.
Aligned means the two meanings occur in the same order as in the reference.
With reversed order, following the first name gives the wrong answer.</p>
<p>The original Paired key is the main test. Paired learned to match neighboring
passages. Copy practiced reconstruction. Unpaired used displaced neighbors.
The authors wrote the examples before scoring. The model receives no meaning labels.
There are eight words and repeated changes to the same example.
Scores are cosine similarities after centering within each word and pair of names.
A tie earns half a point.</p>
</details>
</section>
<script>
const d=__PAYLOAD__
const by=id=>document.getElementById(id)
const methods=Object.keys(d.scores)
const pct=v=>(100*v).toFixed(1)+'%'
const letter=k=>['A','B'][k]
const main='Paired-Key'
const params=new URLSearchParams(location.hash.slice(1))
let i=Number(params.get('case')||1)-1
if(!Number.isInteger(i)||i<0||i>=512)i=0
let answered=false,pick=-1
for (const w of d.words) by('word').add(new Option(w,w))
for (const m of methods) by('method').add(new Option(m.replaceAll('-',' '),m))
by('method').value=methods.includes(params.get('method'))?params.get('method'):main
function sentence(x,w,pair){
 const names=pair?['Ben','Tom']:['Tim','Sam']
 return d.text[x].trim().split(' ').map(t=> {
    const word=t.replace('.','')
    if(names.includes(t))return '<b class="name'+names.indexOf(t)+'">'+t+'</b>'
    return word===w?t.replace(word,'<mark>'+word+'</mark>'):t
 }).join(' ')
}
function explanation(method){
 if (method==='First')return 'Only the opening name. Its success depends entirely on sentence order.'
 if (method==='Counts')return 'Counts of all subwords. Both options always tie.'
 if (method==='Sorted')return 'Recover the two sentences, put them in alphabetical order by actor and run the Paired writer again.'
 if (method==='LocalCounts')return 'Count subwords in each recovered sentence and compare the two counts in name order.'
 if (method==='LocalTable')return 'Average the Paired input embeddings in each recovered sentence and compare in name order.'
 if (method==='LocalKey')return 'Encode each recovered sentence twice in the same 16-subword window. Join the two keys in name order.'
 let part=method.includes('Message')?'512-coordinate stored message':'128-coordinate search projection'
 if(method.endsWith('-Masked'))part+=' after replacing both names with Max'
 if(method.endsWith('-Change'))part+=' minus a second reading with both names replaced by Max'
 return 'Uses the '+part+'.'
}
function draw(){
 const w=d.words[i>>6],pair=(i>>4)&1,m=by('method').value
 const direction=(i>>3)&1,qo=(i>>2)&1,co=(i>>1)&1,a=i&1,flip=d.shuffle[i]
 const q=(i>>3)*4+2*qo+a
 const target=((i>>3)^1)*4+2*co
 const gold=a^flip,chosen=d.scores[m]
 const sims=[chosen.sim[2*i+flip],chosen.sim[2*i+1-flip]]
 const winner=Math.abs(sims[0]-sims[1])<=1e-9?-1:Number(sims[1]>sims[0])
 by('word').value=w
 by('status').textContent=(i+1)+' / 512'
 by('question').innerHTML=sentence(q,w,pair)
 for (let k=0;k<2;k++){
    const card=by(k===0?'left':'right')
    card.querySelector('.text').innerHTML=sentence(target+(k^flip),w,pair)
    card.querySelector('.badge').textContent=answered?
      (k===gold?'Same roles':'Swapped roles')+' · cosine '+sims[k].toFixed(4):''
    card.className='card'+(answered?k===gold?' yes':' no':'')
 }
 const pred=winner<0?'Tie':(winner===gold?'Correct':'Miss')+' · method picked '+letter(winner)
 by('feedback').textContent=answered?
   ((pick<0?'':'You picked '+letter(pick)+' · ')+pred+' · '+(qo===co?'aligned':'reversed')+' order'):''
 by('reveal').textContent=answered?'Hide answer':'Show answer'
 by('aggregate').textContent=pct(chosen.rate)+' overall · '+pct(chosen.orders[0])+' aligned · '+pct(chosen.orders[1])+' reversed'
 by('hint').textContent=explanation(m)
 by('matrix').innerHTML=methods.map(k=>{
    const z=d.scores[k]
    return '<tr class="'+(k===m?'active':'')+'"><td>'+k.replaceAll('-',' ')+'</td><td>'+
      pct(z.rate)+'</td><td>'+pct(z.orders[0])+'</td><td>'+pct(z.orders[1])+'</td><td>'+z.breadth+'/8</td></tr>'
 }).join('')
 history.replaceState(null,'','#case='+(i+1)+'&method='+m)
}
function jump(k){i=(k+512)%512;answered=false;pick=-1;draw()}
function show(k){pick=k;answered=true;draw()}
by('left').onclick=()=>show(0)
by('right').onclick=()=>show(1)
by('back').onclick=()=>jump(i-1)
by('next').onclick=()=>jump(i+1)
by('actors').onclick=()=>jump(i^1)
by('reverse').onclick=()=>jump(i^2)
by('reference').onclick=()=>jump(i^4)
by('word').onchange=()=>jump(by('word').selectedIndex*64)
by('reveal').onclick=()=>{answered=!answered;pick=-1;draw()}
by('method').onchange=draw
draw()
</script></body></html>"""


def create(out,text,views,verify):
    methods=['Paired-Key','Paired-Message','First','Counts','Sorted','LocalKey','LocalTable','LocalCounts']
    methods+=sorted(set(views)-set(methods))
    scores={}
    for name in methods:
        with np.load(out/(name+'.npz')) as a:
            scores[name]=dict(**views[name],sim=a['sim'].ravel().tolist())
    shuffle=np.random.default_rng(3683).permutation(np.repeat([0,1],256)).tolist()
    content=dict(words=WORDS,scores=scores,text=text,shuffle=shuffle)
    packed=json.dumps(content,separators=(',',':'),allow_nan=False)
    assert '<' not in packed and '>' not in packed
    html=PAGE.replace('__PAYLOAD__',packed)
    path=out/'examples.html'
    if verify:
        assert path.read_text()==html
    else:
        with path.open('x') as f:
            f.write(html)
