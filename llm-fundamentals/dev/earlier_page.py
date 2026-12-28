"""Build the F106 offline viewer and inspect paired changes on repeated passages."""
import json
from pathlib import Path
import sys

import numpy as np

ARMS = ('clock', 'fixed', 'lag', 'recent')


def passage_data(z, arm, skill):
    paid, vote, ready, moved, won, loss = (z[f'{arm}_{skill}_{k}'] for k in
                                            ('paid', 'vote', 'ready', 'moved', 'won', 'loss'))
    # One hex digit per eight targets. Low two bits encode the state.
    status = np.select([vote, paid, ready], [3, 2, 1], 0) + moved*4 + won*8
    assert (paid.sum(-1) == 8).all()
    return [[[''.join(format(int(i), 'x') for i in row), round(float(score), 8)]
             for row, score in zip(phase, means, strict=True)]
            for phase, means in zip(status, loss.mean(-1), strict=True)]


def page(root):
    report = json.loads((root/'summary.json').read_text())
    traces, scores, delays = {}, [], []
    for name, item in report['cases'].items():
        with np.load(root/'traces'/(name+'.npz')) as z:
            traces[name] = {s: [passage_data(z, a, s) for a in ARMS] for s in 'GSH'}
            if item['change'] == 'io':
                scores.append([z[a+'_G_loss'].mean(-1) for a in ARMS])
                delays.append([item[a]['first_vote'] for a in ARMS])
    scores, delays = np.array(scores), np.array(delays)
    assert scores.shape == delays.shape == (4, 4, 4, 32)
    for j, arm in enumerate(ARMS[:-1]):
        delta = (scores[:, -1] - scores[:, j]).mean(axis=(0, 1))
        shift = delays[:, -1] - delays[:, j]
        print(f'Recent vs {arm} on G after the swap')
        print(f'  First vote earlier {(shift<0).sum()}, same {(shift==0).sum()}, later {(shift>0).sum()}')
        print(f'  Lower loss on {(delta<0).sum()}/32 passages after averaging histories and offsets, '
              f'mean difference {delta.mean():+.8f}')
    embed = dict(traces=traces, totals=report['totals'],
                 gaps={k: [[v[a]['scores'][s]['gap'] for s in ['G','S','H','online']]
                           for a in ARMS] for k, v in report['cases'].items()})
    return TEMPLATE.replace('__DATA__', json.dumps(embed, separators=(',', ':'), allow_nan=False))


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>F106 · When should a backup check in?</title>
<style>
:root{color-scheme:light;--ink:#152e36;--sea:#04665d;--line:#d3dfdc;--rust:#963e22}
*{box-sizing:border-box}
body{font:16px/1.48 system-ui,sans-serif;font-variant-numeric:tabular-nums;color:var(--ink);
 background:#f3f2e9;margin:32px auto;padding:0 16px;max-width:980px}
h1,h2{font-family:Georgia,serif;line-height:1.05;margin:.35em 0}
h1{font-size:clamp(32px,5vw,53px);letter-spacing:-.025em} h2{font-size:29px}
p{max-width:78ch;margin:.6em 0 1em}small,footer{color:#496365}
header{color:var(--sea);font-weight:700;letter-spacing:.12em;font-size:13px}
section{background:white;border-radius:18px;padding:clamp(12px,3vw,27px);margin:20px 0}
button,select{background:white;color:inherit;font:inherit;border:1px solid #9faeaf;border-radius:7px;
 padding:6px 10px;cursor:pointer}
button:hover,button:focus,select:focus{border-color:var(--sea);outline:2px solid #bbe4da}
button{font-weight:600}a,b{color:var(--sea)}
.controls{display:flex;flex-wrap:wrap;align-items:flex-end;gap:10px;margin:18px 0}
.controls button{color:white;background:var(--sea);border-color:var(--sea)}
label{display:inline-grid;gap:3px;font-size:14px}
select{font-size:16px;max-width:100%}
.scroll{overflow-x:auto}
table{font-size:15px;border-collapse:collapse;width:100%;white-space:nowrap;text-align:right}
th,td{padding:8px 10px;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left;padding-left:0}
td.bad{background:#faebe4;color:var(--rust)}
tr.focus{background:#eff9f6}#grid button{border:0;padding:0;line-height:1.65;color:var(--sea)}
.bar{display:flex;height:13px;overflow:hidden;background:#eef1f0;border-radius:3px}
.bar i{background:#acbbbf}.bar i:nth-child(2){background:var(--sea)}.bar i:nth-child(3){background:#c16640}
.bar i:nth-child(4){background:#d9ae66}
#metric{margin:6px 0 15px}
.row{display:flex;gap:8px;justify-content:space-between;flex-wrap:wrap;font-size:15px}
.track{display:grid;grid-template-columns:repeat(16,1fr);gap:3px;margin:5px 0 13px}
.block{background:#e6e9ec;color:var(--ink);border-radius:4px;min-width:0;display:inline-grid;place-items:center;
 font:700 16px/1 system-ui;padding:0;vertical-align:middle}
.track .block{height:29px;cursor:default}.track .block:nth-child(4n+1):not(:first-child){margin-left:4px}
.s1{background:repeating-linear-gradient(135deg,#e5b097 0 3px,#fae6dc 3px 7px)}
.s2{background:#f2ce82}.s3{background:var(--sea);color:white}
.legend{display:flex;flex-wrap:wrap;font-size:14px;gap:7px 14px}
.legend i{width:18px;height:18px;margin-right:4px}
#detail{min-height:2em;font-size:14px;color:var(--sea)}
#cue{font-size:14px;margin-bottom:16px}
@media(max-width:510px){body{font-size:15px;padding:0 10px}.track{gap:2px}
.track .block:nth-child(4n+1):not(:first-child){margin-left:1px}th,td{padding:7px 5px}.row{font-size:13px}
#means,#means tbody,#means thead{display:block}
#means tr{display:grid;grid-template-columns:1fr 1fr 1.3fr 1.3fr;border-bottom:1px solid var(--line)}
#means td,#means th{font-size:14px;padding:6px 1px;border:0}
#means th:last-child{display:none}
#means td:last-child{grid-column:1/-1;padding:0 0 8px}
#means .bar{height:10px}
#historyTable,#historyTable tbody,#historyTable thead{display:block}
#historyTable tr{display:grid;grid-template-columns:repeat(4,1fr)}
#historyTable tbody th{grid-column:1/-1;padding-bottom:3px;border:0}
#historyTable thead th:first-child{display:none}
#historyTable td,#historyTable thead th{font-size:clamp(12px,3.9vw,14px);padding:6px 1px;text-align:center}}
</style></head><body>
<header>F106 &nbsp; / &nbsp; BACKUP VOTING &nbsp; / &nbsp; 2701</header>
<h1>When should a backup check in?</h1>
<p>Using recent errors brought the first vote forward by four characters on average compared with Fixed.
On returning stories after an i/o swap, voting on every scheduled slot still gave the
lowest loss at half the backup forecasts.</p>
<section>
<h2>What happened after the swap?</h2>
<p>We replayed 32 story excerpts under four histories and four offsets. Wait counts
characters before the first vote. Loss and the gap from continuous voting use all
128 targets, in bits per character. Lower is better.</p>
<div class="scroll"><table id="means">
<thead><tr><th>Policy</th><th>Wait</th><th>Loss</th><th>Gap</th><th style="min-width:160px">Where the gap arose</th></tr></thead>
<tbody id="overall"></tbody></table></div>
<p class="legend"><span><i class="block" style="background:#acbbbf"></i>Before first vote</span>
<span><i class="block s3"></i>Voting</span>
<span><i class="block" style="background:#c16640"></i>Ready without a slot</span>
<span><i class="block" style="background:#d9ae66"></i>Asleep again</span></p>
<small>All four schedules missed the +0.03 limit on the four spelling returns.
The bars add the loss differences over different sets of targets for each policy.</small>
</section>
<section id="explore">
<h2>Follow a single visit</h2>
<p>Each row pays for eight of sixteen blocks. Each block covers eight characters.
Clock always votes on schedule. Fixed requires a successful check in one of
the last two paid blocks. Recent can move a check earlier after high pair loss.
Lag uses the same signal delayed by 128 characters.</p>
<div class="controls">
<label>History<select id="history"></select></label>
<label>Visit<select id="visit"><option value="G">G · Stories</option><option value="S">S · Shakespeare</option><option value="H">H · More new text</option></select></label>
<label>Offset<select id="phase"></select></label><label>Passage<select id="story"></select></label>
<button id="next">Next changed schedule</button></div>
<div id="cue"></div>
<div class="legend"><span><i class="block s0"></i>Asleep</span><span><i class="block s1"></i>Ready without a slot</span>
<span><i class="block s2"></i>Check only</span><span><i class="block s3"></i>Vote</span>
<span><i class="block">↑</i>Advanced</span></div><p></p>
<div id="tracks"></div>
<div id="detail" aria-live="polite">Point to a block for details.</div>
<small>Scores cover the whole visit. A check needs to beat the moving pair by
more than 0.03. Its outcome first applies to the following paid block.</small>
</section>
<section>
<h2>All twelve histories</h2>
<p>Each history averages all four offsets. Shaded cells exceed the +0.03 limit relative
to continuous voting. Choose a history to inspect its schedules above.</p>
<label>Mean gap on <select id="metric"><option>G visits</option><option>S visits</option>
<option>H visits</option><option>Stream H</option></select></label>
<div class="scroll"><table id="historyTable"><thead><tr><th>History</th><th>Clock</th><th>Fixed</th><th>Lag</th><th>Recent</th></tr></thead>
<tbody id="grid"></tbody></table></div>
<p><small>SG and GS give the order of Shakespeare and story training. H had ordinary
spelling, swapped i and o, or started with repeated z. Each suffix counts earlier G
excerpts. Every policy used half the backup forecasts on H and each visit.</small></p>
</section>
<footer>Replayed on shared forecasts without new training. <a href="summary.json">Open all scores</a></footer>
<script>
const data=__DATA__, $=id=>document.getElementById(id);
const keys=Object.keys(data.traces), arms=['Clock','Fixed','Lag','Recent'];
const gap=n=>(n>0?'+':'')+n.toFixed(5);
const states=['Asleep','Ready without a slot','Check only','Vote'];
function fill(id,values){for(const v of values)$(id).add(new Option(v,v))}
fill('history',keys); fill('phase',[0,8,16,24]); fill('story',Array.from({length:32},(_,i)=>i+1));
$('overall').innerHTML=arms.map(a=>{
 const d=data.totals[a.toLowerCase()], g=d.parts.reduce((v,w)=>v+w,0);
 return '<tr><th>'+a+'</th><td>'+d.wait.toFixed(2)+'</td><td>'+d.costs[3].toFixed(5)+
 '</td><td>'+gap(g)+'</td><td><div class="bar">'+d.parts.map(v=>'<i title="'+gap(v)+'" style="width:'+
 (v/.15*100)+'%"></i>').join('')+'</div></td></tr>'
}).join('');
function grid(){
 const i=$('metric').selectedIndex;
 $('grid').innerHTML=keys.map(k=>'<tr class="'+(k===$('history').value?'focus':'')+'"><th><button>'+
 k+'</button></th>'+data.gaps[k].map(g=>'<td class="'+(g[i]>.03?'bad':'')+'">'+gap(g[i])+'</td>').join('')+'</tr>').join('');
 for(const b of $('grid').querySelectorAll('button'))b.onclick=()=>{
   $('history').value=b.textContent;
   if(i<3)$('visit').selectedIndex=i;
   render();$('explore').scrollIntoView()
 };
}
function sample(){return data.traces[$('history').value][$('visit').value]}
function render(){
 const p=$('phase').selectedIndex,s=$('story').selectedIndex;
 $('cue').textContent=p===0?'At offset zero both slots are already as early as possible.':
 'The two scheduled blocks repeat every 32 targets. Advances stay inside those 32 targets.';
 $('tracks').innerHTML=sample().map((rows,j)=>{
   const [code,cost]=rows[p][s], ids=[...code].map(x=>parseInt(x,16));
   const n=ids.filter(x=>(x&3)===3).length;
   return '<div class="row"><b>'+arms[j]+'</b><span>'+n+' of 8 paid blocks voting · '+cost.toFixed(5)+'</span></div>'+
    '<div class="track">'+ids.map((x,i)=>{
      const k=x&3, desc=arms[j]+' · '+(i*8+1)+'–'+(i*8+8)+' · '+states[k]+(x&4?' · Advanced':'')+
       ((k>=2&&j>0)?(x&8?' · Won check':' · Failed check'):'');
      return '<span role="img" tabindex="0" aria-label="'+desc+'" class="block s'+k+'">'+(x&4?'↑':'')+'</span>'
    }).join('')+'</div>'
 }).join('');
 $('detail').textContent='Point to a block for details.';
 for(const b of $('tracks').querySelectorAll('.block'))b.onfocus=b.onpointerenter=()=>{$('detail').textContent=b.getAttribute('aria-label')};
 grid()
}
$('next').onclick=()=>{
 const m=sample(),now=$('phase').selectedIndex*32+$('story').selectedIndex;
 for(let d=1;d<=128;d++){
   const i=(now+d)%128,p=Math.floor(i/32),s=i%32;
   const paid=j=>[...m[j][p][s][0]].map(c=>parseInt(c,16)&2).join('');
   if(paid(3)!==paid(1)){$('phase').selectedIndex=p;$('story').selectedIndex=s;render();return}
 }
 $('cue').textContent='No change in paid slots for this history and visit.'
};
for(const id of ['history','visit','phase','story'])$(id).onchange=render;
$('metric').onchange=grid;
$('history').value='SG-io-20'; $('phase').value='16'; render();
</script></body></html>
"""


if __name__ == '__main__':
    out = Path(sys.argv[1])
    (out/'comparison.html').write_text(page(out))
