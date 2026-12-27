"""Offline inspection of C35 binding, alternatives and causal interventions."""
import json


def render(data):
    payload = []
    for d in data:
        row = {k: d[k] for k in ('seed', 'tiles', 'skills', 'buttons')}
        row['cells'] = []
        for c in d['cells']:
            entry = {k: c[k] for k in ('order', 'meaning', 'wins')}
            entry['tests'] = {}
            for route, trial in c['tests'].items():
                answers = [[v.index('1') for v in (a[0], *a[2:])] for a in trial['answers']]
                entry['tests'][route] = dict(query=trial['query'], paths=trial['paths'], results=answers)
            row['cells'].append(entry)
        payload.append(row)
    return HTML.replace('SAVED_ROWS', json.dumps(payload, separators=(',', ':')))


HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>C35 · A cue for either group</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f8f6ee;color:#123333;font:16px/1.5 system-ui,sans-serif}
main{max-width:1030px;margin:auto;padding:28px 4vw}h1{font:700 clamp(1.8rem,4vw,3.1rem)/1.1 Georgia;margin:8px 0 18px}
h2{margin:0 0 12px;font-size:1.2rem}small,.kicker{color:#146e64;font-weight:700}
p{max-width:78ch;margin:.75em 0}.kicker{letter-spacing:.08em;font-size:.82rem}
section{padding:20px;background:white;border:1px solid #dbdfd3;border-radius:12px;margin:15px 0}
.controls{display:flex;flex-wrap:wrap;align-items:end;gap:10px}
select,input,button{accent-color:#07675b;font:inherit}select,button{padding:6px 9px;border-radius:6px;border:1px solid #bacac6;background:#f8faf6;color:inherit;cursor:pointer}
label{font-size:.91rem;display:grid;gap:4px}label.line{display:flex;align-items:center;gap:8px}input[type=range]{max-width:100%}
.row{display:flex;gap:10px;flex-wrap:wrap;margin:12px 0}figure{margin:0;flex:1;max-width:162px;min-width:96px}
.grid{display:grid;grid-template-columns:repeat(6,1fr);gap:2px;padding:5px;border-radius:6px;background:#d2dcd6}
.grid i{aspect-ratio:1;background:white}.grid .on{background:#618583}.grid .mark{background:#ed682c;border-radius:50%}.grid .read{background:#07675b}
figcaption{font-size:.85rem;margin-bottom:4px}.stats{display:flex;gap:10px;flex-wrap:wrap}
.stats>div{flex:1;min-width:116px;background:#edf5ed;padding:.6rem;border-radius:8px;font-size:.9rem}
.stats b{font-size:1.5rem;display:block}.bad{color:#953611;background:#fff1e7!important}code{font-size:1.05em}
@media(max-width:460px){main{padding:16px 10px}section{padding:12px}.row{gap:12px 8px}figure{min-width:90px}}
</style></head>
<body><main>
<div class="kicker">C35 &nbsp;·&nbsp; REUSING FROZEN SKILLS</div>
<h1>Can a cue select either group?</h1>
<p>A rotates a tile clockwise. B mirrors it. C reads the orange mark and lights a button
using a learned map. Both groups use the same skills in opposite orders.</p>
<div class="stats"><div><b>100%</b>Learned</div><div><b>50%</b>Always first</div>
<div><b>50%</b>Fixed mapping</div><div><b>0%</b>Reversed credit</div></div>
<p>6,144 forecasts on longer commands, reusing 384 tiles across the two possible cue
meanings and two candidate orders. Change one control at a time to compare paired tests.</p>
<section>
<h2>1 &nbsp; Choose a training history</h2>
<div class="controls">
<label>Seed<select id="seed"><option>0</option><option>1</option></select></label>
<label>Candidate order<select id="order"><option>AB first</option><option>BA first</option></select></label>
<label>Hidden assignment<select id="meaning"><option>u = AB, v = BA</option><option selected>u = BA, v = AB</option></select></label>
<label>Cue<select id="cue"><option>u</option><option>v</option></select></label>
</div>
<p>Each group tried the cue on 36 lessons. The learner received only a final success bit after each forecast.</p>
<div id="score" class="stats"></div>
</section>
<section><h2>2 &nbsp; Follow the mark</h2>
<div class="controls">
<label>Context<select id="context"><option value="gC">Familiar</option><option value="gAC" selected>Group first</option><option value="BgC">Group second</option></select></label>
<label>Tile <span id="counter"></span><input type="range" id="tile" min="1" max="192" value="1"></label>
<button id="next">Next tile</button>
<label class="line"><input type="checkbox" id="donor">Replace first result</label>
</div>
<p id="query"></p>
<div id="boards" class="row"></div>
<p id="explain"></p>
</section><section>
<h2>3 &nbsp; Compare the saved forecasts</h2>
<p>These answers always use the original input. Numbers identify buttons from 1 to 36 in row order.</p>
<div id="answers" class="stats"></div>
<p id="target"></p></section>
<p><small>Only the cue binding was learned here. Group boundaries and candidate pairs were supplied.</small></p>
</main><script>
const DATA=SAVED_ROWS;
const $=id=>document.getElementById(id), index=id=>$(id).selectedIndex;
function draw(tile,label,isRead=false){
 return '<figure><figcaption>'+label+'</figcaption><div class="grid">'+Array.from(tile,x=>
  '<i class="'+(x==='2'?'mark':x==='1'?(isRead?'read':'on'):'')+'"></i>').join('')+'</div></figure>';
}
const call=(d,x,p)=>d.skills[p].map(i=>i<36?x[i]:(x[i-36]==='2'?'1':'0')).join('');
function display(){
 const d=DATA[index('seed')], c=d.cells[2*index('order')+index('meaning')], cue=$('cue').value;
 const trial=c.tests[$('context').value.replace('g',cue)], steps=trial.paths.learned;
 const i=Number($('tile').value)-1,j=(i+1)%192, donor=$('donor').checked;
 const [target,swapped,...values]=trial.results[i];
 $('score').innerHTML=c.order.map((p,k)=>'<div><b>'+p+' &nbsp; '+c.wins[cue][k]+'/36</b>Candidate '+(k+1)+'</div>').join('');
 $('counter').textContent=(i+1)+' / 192';
 $('query').innerHTML='Input symbols <code>'+trial.query+'</code> expand to <b>'+steps.join(' → ')+'</b>.';
 let tile=d.tiles[i], frames=draw(tile,'Input');
 if(donor){tile=d.tiles[j];frames+=draw(tile,'Donor #'+(j+1));}
 steps.forEach((step,k)=>{
   for(const p of step) tile=call(d,tile,p);
   frames+=draw(tile,(k===0&&donor?'Replaced ':'')+step,step==='C');
 });
 $('boards').innerHTML=frames;
 const actual=tile.indexOf('1');
 if(actual!==(donor?swapped:values[0])) throw Error('Saved result and reconstruction disagree');
 $('explain').textContent=donor?'The first callable now passes the result for tile '+(j+1)+'. The output follows its mark to button '+(actual+1)+' instead of '+(target+1)+'.':
 'The selector chose '+steps.find(s=>s.length===2)+' and pressed button '+(actual+1)+'. Try reversing candidate order or replacing the first result.';
 $('answers').innerHTML=['Learned','Always first','Always AB','Fixed mapping','Reversed credit'].map((k,j)=>
 '<div class="'+(values[j]===target?'':'bad')+'"><b>'+(values[j]+1)+'</b>'+k+'</div>').join('');
 $('target').textContent='Correct button for the original tile is '+(target+1)+'. Fixed mapping always uses u = AB and v = BA.';
}
for(const el of document.querySelectorAll('select,input')) el.oninput=display;
$('next').onclick=()=>{$('tile').value=1+Number($('tile').value)%192;display();};
display();
</script></body></html>"""
