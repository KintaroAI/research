"""C60 offline comparison of admissions, sampled votes and actual transfer."""
import json

from limited_memory import permutation


def page(summary, traces, sources):
    compact = []
    for report, trace, source in zip(summary, traces, sources, strict=True):
        skills = source['skills']
        cues = {}
        for cue, info in report['cues'].items():
            target = info['target']
            goal = permutation(skills, target)
            def describe(slot):
                word, trials, _, count, _, _, score = slot
                same = permutation(skills, word) == goal
                role = 'Target' if same and len(word) == len(target) else 'Alias' if same else ''
                return [word, trials, count, round(score, 6), role]
            rules = {}
            for name, stats in info['rules'].items():
                blocks = trace['cues'][cue]['rules'][name]['blocks']
                rules[name] = dict(stats, blocks=[[b['best'], b['ties'], list(map(describe, b['slots']))]
                                                  for b in blocks])
            cues[cue] = dict(info, rules=rules)
        compact.append(dict(report, cues=cues))
    return """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>C60 · Earlier admission</title>
<style>
*{box-sizing:border-box}
body{max-width:1020px;margin:4vh auto;padding:0 14px;background:#f7f4ed;color:#19363b;
font:16px/1.5 system-ui;font-variant-numeric:tabular-nums}
header{font-size:13px;font-weight:700;color:#216d64;letter-spacing:.1em}
h1{font:600 clamp(29px,5vw,46px)/1.12 Georgia,serif;letter-spacing:-.035em;margin:.3em 0}
h2{font-size:19px;line-height:1.3;margin:0 0 8px}p{margin:7px 0;max-width:82ch}
section{margin-top:15px;background:white;border:1px solid #d8ddd9;padding:18px;border-radius:12px}
label,button,input,select{font:inherit;color:inherit}
label{display:inline-flex;font-weight:650;align-items:center;gap:7px;margin:5px 8px 4px 0}
select,button{border:1px solid #a6bbb7;background:white;border-radius:6px;padding:7px;cursor:pointer}
button:disabled{opacity:.45;cursor:default}button:hover,select:hover{background:#ebf3f0}
table{font-size:14px;border-collapse:collapse;width:100%;text-align:right;margin:12px 0}
td,th{padding:6px 3px;border-bottom:1px solid #dce3df}th:first-child{text-align:left}
thead th{font-weight:550}tbody tr.selected{background:#e4f5ef}
.hint,section p{font-size:14px;color:#415a5a}
.line{display:grid;grid-template-columns:95px auto;align-items:center;gap:5px;margin:9px 0}
.cells{display:grid;grid-template-columns:repeat(80,minmax(0,1fr));gap:1px}
.cells button{height:28px;padding:0;border:0;border-radius:2px}
.cells button:hover,.cells button.now{outline:2px solid #183443;z-index:1}
.absent{background:#e1e6e4}.stored{background:#f1ac42}.won{background:#13766b}
.key,.controls,.jump{display:flex;align-items:center;gap:9px;flex-wrap:wrap;margin-top:13px}
.key{font-size:14px;color:#354f4f}.key i{display:inline-block;width:11px;height:11px;margin-right:5px}
.controls input{flex:1;min-width:90px;accent-color:#14685f}
.controls b{min-width:6em}.jump button{padding:4px 8px;font-size:14px}
.grid{display:grid;gap:14px;grid-template-columns:1fr 1fr}
@media(max-width:860px){.grid{display:block}}
@media(max-width:600px){body{padding:0 9px}section{padding:12px 9px}
.line{display:block;font-size:14px}.cells{margin-top:4px}.cells button{height:19px}
th,td{padding:5px 1px}table,.key,.jump button{font-size:12px}
label,button{font-size:14px}.jump{gap:5px}.controls{gap:5px}}
</style>
<header>LEARNING CELLS &nbsp; / &nbsp; C60</header>
<h1>When should a new operation get a slot?</h1>
<p>Merit replaces the weakest candidate every 32 trials. Early spends all 39 replacements
at 16-trial intervals. Each has a Clock control that replaces slots in turn.
Full keeps every operation it sees.</p>
<label>Seed <select id="seed"></select></label>
<label>Cue <select id="cue"></select></label>
<label>Inspect <select id="arm"></select></label>
<span id="draw" class="hint"></span>
<section><h2 id="goal"></h2>
<p>Each mark shows the vote after 16 more trials. Pick a mark to inspect that policy's slots.
Matching the target requires its length and tile transformation. The answer key is for scoring only.</p>
<div class="key"><span><i class="absent"></i>Missing</span><span><i class="stored"></i>Stored, lost vote</span>
<span><i class="won"></i>Won vote</span></div>
<div id="lines"></div>
<div class="controls"><button id="prev" aria-label="Previous vote">−16</button>
<input id="trial" type="range" aria-label="Trials" min="16" max="1280" step="16" value="256">
<button id="next" aria-label="Next vote">+16</button><b id="at"></b></div>
<div class="jump">Frozen tests <button>64</button><button>256</button><button>640</button><button>1280</button></div>
</section>
<div class="grid" aria-live="polite"><div>
<section><h2>Full history of this cue</h2>
<p>First entry and first sampled win are trial numbers.
Out counts target evictions. Loss counts times the target stopped winning but stayed in memory.</p>
<div id="events"></div><p id="when"></p></section>
<section><h2 id="test"></h2>
<p>Across four cues. Stored and Won require the correct length and effect.
Transfer counts correct buttons when the winning operation is used in two longer paths.</p>
<div id="scores"></div></section></div>
<section><h2 id="detail"></h2><p id="summary"></p><div id="slots"></div>
<p>Votes use correlation between occurrence count and success. Age counts trials since admission
and Uses includes overlapping occurrences. Full also counts absences before first sight.
An alias has the correct effect at another length.</p></section></div>
<script>
const data=DATA, el=id=>document.getElementById(id);
const names=Object.keys(data[0].totals), cuts=[64,256,640,1280];
for(const id of ['seed','cue','arm']){
 const options=id==='seed'?data.map(r=>r.seed):id==='cue'?Object.keys(data[0].cues):names;
 for(const option of options)el(id).add(new Option(option,option));
}
el('arm').value='Early';el('cue').value='v';
function table(id,head,rows){
 el(id).innerHTML='<table><thead><tr>'+head.map(t=>'<th scope="col">'+t+'</th>').join('')+
 '</tr></thead><tbody>'+rows.map(([active,n,...values])=>'<tr class="'+(active?'selected':'')+'"><th scope="row">'+n+
 '</th>'+values.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
}
function render(){
 const d=data[+el('seed').value],c=el('cue').value, r=d.cues[c], arm=el('arm').value;
 const t=+el('trial').value, i=t/16-1, selected=r.rules[arm];
 el('draw').textContent=d.seed<2?'C38 replay':'Fresh draws on seed '+(d.seed-2)+' tiles';
 el('goal').textContent='Cue '+c+' · target '+r.target+' · first seen at '+r.first_seen;
 el('at').textContent='Trial '+t;el('prev').disabled=t===16;el('next').disabled=t===1280;
 el('lines').innerHTML=names.map(n=>'<div class="line"><b>'+n+'</b><div class="cells">'+
 r.rules[n].status.map((v,j)=>{
 const title=n+' at '+16*(j+1)+' · '+v;
 return '<button title="'+title+'" aria-label="'+title+'" data-arm="'+n+'" data-trial="'+16*(j+1)+
 '" class="'+v+(j===i?' now':'')+'"></button>'}).join('')+'</div></div>').join('');
 table('events',['Policy','Entry','Win','Out','Loss'],names.map(n=>{
 const s=r.rules[n];return [n===arm,n,s.admitted[0]||'—',s.first_win||'—',s.evicted.length,s.lost_vote.length]}));
 const list=a=>a.join(', ')||'none';
 el('when').textContent=arm+' entries '+list(selected.admitted)+' · exits '+list(selected.evicted)+
 ' · lost votes while stored '+list(selected.lost_vote);
 const last=cuts.filter(x=>x<=t).pop();
 el('test').textContent=last?'Frozen after '+last+' trials':'First frozen test at 64';
 if(last)table('scores',['Policy','Stored','Won','Transfer'],names.map(n=>{
 const s=d.totals[n][last];return [n===arm,n,s.present,s.recovered,s.transfer+' / 1536']}));
 else el('scores').innerHTML='';
 const [winner,ties,slots]=selected.blocks[i];
 el('detail').textContent=arm+' at '+t+' · '+slots[winner][0]+' wins';
 el('summary').textContent=slots.length+' slots occupied · '+ties+' at the top score';
 table('slots',['Word','Age','Uses','Score','Role'],slots.map(([word,age,count,score,role],j)=>
 [j===winner,word,age,count,score.toFixed(3),role]));
}
el('lines').onclick=e=>{if(e.target.dataset.arm){el('arm').value=e.target.dataset.arm;el('trial').value=e.target.dataset.trial;render()}};
document.querySelectorAll('.jump button').forEach(b=>b.onclick=()=>{el('trial').value=b.textContent;render()});
el('prev').onclick=()=>{el('trial').stepDown();render()};
el('next').onclick=()=>{el('trial').stepUp();render()};
document.querySelectorAll('select').forEach(s=>s.onchange=render);el('trial').oninput=render;render();
</script></html>
""".replace('DATA', json.dumps(compact, separators=(',', ':')))
