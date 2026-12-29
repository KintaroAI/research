"""Offline view of F143. Reads aggregate scores and raw timing samples."""
import json
from pathlib import Path
from statistics import median
import sys


def summary(out):
    def load(name):
        return json.loads((out/(name+'.json')).read_text())

    setup = load('setup')
    text, cues = {}, {}
    for folder, task in [(text, 'text'), (cues, 'cue')]:
        for path in sorted(out.glob(task+'-*.json')):
            row = load(path.stem)
            folder.setdefault(row['arm'], {})[str(row['seed'])] = row
    timing = load('timing')
    speeds = {}
    for row in timing['rows']+timing['training_shape']:
        name = str(row['t']) if row['b']==1 else 'train'
        speeds.setdefault(name, {})[row['arm']] = dict(
            forward=median(row['forward_ms']), update=median(row['update_ms']),
            memory=row['peak_mib'], slots=row['cost']['causal_slots'])
    projection = {}
    for row in timing['projections']:
        key = str(row['width'])
        projection.setdefault(key, {})['dense' if row['groups']==1 else 'packed'] = median(row['forward_ms'])

    def final(arm, seed):
        return text[arm][seed]['history'][-1]['bpb']

    seeds = ['1431', '1432']
    quality = all(final('Cross', s) < setup['bigram'][s] and
                  final('Cross', s) <= final('Dense', s)+.2 for s in seeds)
    wiring = all(final('Cross', s) < min(final('Fixed', s), final('Random', s)) for s in seeds)
    cue = all(min(cues[a][s]['accuracy']) >= .90 for a in ['Dense', 'Cross'] for s in seeds)
    cue &= all(cues['Local'][s]['accuracy'] == [.125]*3 for s in seeds)
    long = speeds['16384']
    speed = long['Dense']['update']/long['Cross']['update'] >= 1.2
    decisions = dict(text=quality, speed=speed, cue=cue, wiring=wiring, joint=quality and speed and cue)
    return dict(text=text, cues=cues, speeds=speeds, projection=projection, decisions=decisions,
                bigram=setup['bigram'], gpu=setup['gpu'])


PAGE = '''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Crossed groups · F143</title><style>
body{max-width:1060px;margin:auto;padding:4vw;background:#f6f5f1;color:#172f42;font:16px/1.52 system-ui,sans-serif}
h1{font:clamp(2.6rem,6vw,5rem)/1.04 Georgia;margin:.3em 0}h2{font:2rem Georgia;margin:1.45em 0 .3em}
header{color:#007863;font-weight:650;letter-spacing:.08em}p{max-width:78ch}
a{color:#075e7c}label{font-weight:600}input{width:min(340px,90%);vertical-align:middle;accent-color:#007863}
section{background:#fffefa;border:1px solid #d7d9d3;border-radius:8px;padding:1.1rem;overflow:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{text-align:right;border-bottom:1px solid #d7d9d3;padding:.46em .55em;white-space:nowrap}
td:first-child,th:first-child{text-align:left}th{font-size:.87rem;color:#526875}
tr.highlight{background:#e0f1eb}tr:hover{background:#f9ecdc}
#bands{display:flex;gap:2px;height:72px;margin:18px 0}
#bands div{display:grid;place-items:center;color:white;min-width:0;border-radius:3px}
select{color:inherit;background:#fffefa;border:1px solid #94a2aa;padding:.3em;font:inherit}
#headline{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px;margin:24px 0}
#headline div{padding:.9em;background:#fffefa;border-top:3px solid #007863}
strong{font:2.1em Georgia;display:block}#graph{display:block;width:100%;min-width:540px}
</style><header>F143 &nbsp; / &nbsp; TINYSTORIES &nbsp; / &nbsp; RTX 4090</header>
<h1>A longer view with<br>smaller groups</h1>
<p>Four layers predict the next byte. Cross reads recent text in detail,
pools older blocks and rearranges the channels between layers.</p>
<div id="headline"></div>
<h2>What one query can see</h2>
<section><label>Block <output id="block"></output> of 16 &nbsp;
<input id="where" type="range" min="0" max="15" value="15"></label>
<div id="bands"></div><div id="explain"></div></section>
<p>Each box counts 128-byte blocks. Each blue region has one key and value per head.
Green keeps the previous block intact and the visible part of the current block.
Gray is future text. Cross alternates channel groups AB / CD and AC / BD.
Layer normalization still uses all channels at the same position.</p>
<h2>Where the speed changes</h2>
<section><label>Show <select id="measure"><option value="update">Full update · ms</option>
<option value="forward">Forward · ms</option><option value="memory">Peak update · MiB</option>
<option value="slots">Causal slots per head</option></select></label>
<svg id="graph" viewBox="0 0 780 285" role="img" aria-label="Dense versus crossed measurements"></svg>
<div id="speed"></div></section>
<p>Batch one unless marked. Final row matches the training shape.
Times are medians of five samples. Costs include the output projection.
Training speed tests use throwaway updates. Context above 2,048 measures
speed only. The slot count includes empty summaries and padding on the left.</p>
<h2>Learning real text</h2>
<section><label>Training seed <select id="seed"><option>1431</option><option>1432</option></select></label>
<div id="loss"></div><p id="erase"></p></section>
<p>Lower bits per byte are better. Edge scores the first 16 input offsets of every block.
Small is a narrower dense baseline. Tree uses dense projections with pooled history.
Fixed, Random and Cross vary communication between groups. Local has Cross channels
but never receives the distant summaries.</p>
<h2>Can information travel far?</h2>
<section id="cue"></section>
<p>Separate fits. Read one repeated digit from block 1, 5 or 9 and predict it after
block 16. Each column has 512 choices with eight possible answers. Erasing the older
summaries at test checks the path. This is easier than retrieving one isolated byte.</p>
<h2>Channel width in isolation</h2>
<section id="projection"></section>
<p>Milliseconds for four projection products over 2,048 positions. The packed width stays
128 per group. Excludes attention, regrouping, optimizer and other layers.</p>
<a href="summary.json">Summary</a> · <a href="timing.json">All timing samples</a>
<script>
const data=__DATA__, $=x=>document.getElementById(x), f=(n,d=3)=>n.toFixed(d)
const table=(names,rows)=>'<table><tr>'+names.map(x=>'<th>'+x+'</th>').join('')+'</tr>'+
 rows.map(r=>'<tr class="'+(r[0]==='Cross'?'highlight':'')+'">'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</table>'
const ratio=(x,k='update')=>data.speeds[x].Dense[k]/data.speeds[x].Cross[k]
$('headline').innerHTML=[[f(data.text.Cross[1431].params/1e6,2)+'M','Cross parameters'],
 [f(ratio(16384),2)+'×','update speed at 16,384'],[f(ratio('train'),2)+'×','update speed at 8 × 2,048'],
 [data.decisions.joint?'Passed':'Missed','combined pilot criteria']].map(([v,k])=>'<div><strong>'+v+'</strong>'+k+'</div>').join('')
function ranges(){
 const m=+$('where').value,parts=[]
 if(m<15) parts.push([15-m,'#777e85'])
 parts.push([1,'#007863'])
 if(m>0) parts.push([1,'#308c7e'])
 let left=m-1,i=0
 while(left>0){let take=Math.min(left,1<<i);parts.push([take,['#527c9d','#4872a7','#285b8c','#213b63'][i++]])
 left-=take}
 $('block').textContent=m+1
 $('bands').innerHTML=parts.reverse().map(([n,c])=>'<div style="flex:'+n+';background:'+c+'">'+n+'</div>').join('')
 $('explain').textContent='Distant blocks '+Math.max(0,m-1)+' · active summaries '+i+' · empty slots '+(4-i)
}
function scores(){
 const s=$('seed').value, rows=Object.entries(data.text).map(([a,x])=>[a,x[s].params.toLocaleString('en-US'),
 ...x[s].history.map(v=>f(v.bpb)),f(x[s].history.at(-1).edge)])
 $('loss').innerHTML=table(['Model','Parameters','Start','100','400','1,200','Edge'],rows)
 $('erase').textContent='Cross without old summaries at evaluation scores '+f(data.text.Cross[s].erased.bpb,5)+
 ' bits per byte. The byte bigram scores '+f(data.bigram[s])+'.'
 $('cue').innerHTML=table(['Model','Block 1','Block 5','Block 9','Erased, mean'],
 Object.entries(data.cues).map(([a,x])=>[a,...x[s].accuracy.map(v=>f(100*v,1)+'%'),f(x[s].erased.reduce((a,b)=>a+b)*100/3,1)+'%']))
}
function plot(){
 const k=$('measure').value, labels=Object.keys(data.speeds).filter(x=>x!=='train')
 const arms=['Dense','Small','Tree','Local','Cross'], series=['Dense','Cross']
 const maximum=Math.max(...labels.flatMap(t=>series.map(a=>data.speeds[t][a][k])))
 const pretty=x=>k==='slots'?x.toLocaleString('en-US'):f(x,2)
 $('speed').innerHTML=table(['Bytes',...arms,'Dense / Cross'],[...labels,'train'].map(t=>[
 t==='train'?'8 × 2048':t,...arms.map(a=>pretty(data.speeds[t][a][k])),f(ratio(t,k),2)+'×']))
 let html='<text x="20" y="24" fill="#a4491e">Dense</text><text x="108" y="24" fill="#007863">Cross</text>'
 for(const [i,t] of labels.entries()){
  const x=70+i*105
  html+='<text x="'+x+'" y="267" text-anchor="middle">'+t+'</text>'
  for(const [a,name] of series.entries()){
   const v=data.speeds[t][name][k], h=184*v/maximum
   html+='<rect x="'+(x+30*a-28)+'" y="'+(238-h)+'" width="26" height="'+h+'" fill="'+(a?'#007863':'#a4491e')+'"><title>'+name+' '+pretty(v)+'</title></rect>'
  }
 }
 $('graph').innerHTML=html
}
$('projection').innerHTML=table(['Width','Dense','Packed','Dense / Packed'],Object.entries(data.projection)
 .map(([w,r])=>[w,f(r.dense,4),f(r.packed,4),f(r.dense/r.packed,2)+'×']))
$('where').oninput=ranges
$('measure').onchange=plot
$('seed').onchange=scores
ranges()
scores()
plot()
</script></html>'''


if __name__ == '__main__':
    out = Path(sys.argv[1])
    info = summary(out)
    (out/'summary.json').write_text(json.dumps(info, indent=2, allow_nan=False)+'\n')
    (out/'comparison.html').write_text(PAGE.replace('__DATA__', json.dumps(info)))
    print(info['decisions'])
