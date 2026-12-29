"""F174. An offline, prefix-only inspection of a real head's summary tokens."""
import json
import math
from pathlib import Path
import sys

import torch

import search_routes as study
import search_tree as tree


def example(q, k, v, full, pos, head):
    """Trace the diagram from final decisions. Cross-check the weighted read."""
    cut = int(tree.local_start(pos).item())
    levels = tree.build(k[:, :cut], v[:, :cut])
    route = tree.descend(q[:, -1:], levels, tree.local_start(pos))
    y = tree.read(q[:, -1:], k, v, pos, route, summaries=True)
    h = head
    key, val, query = k[h], v[h], q[h, -1]
    logits = (key @ query) / 8
    p = logits.softmax(-1)
    assert len(p) == pos.item()+1
    torch.testing.assert_close(p @ val, full[h, -1], atol=1e-5, rtol=1e-5)
    dropped = {(level.size, i) for level, ids in route.rejected for i in ids[h, 0].tolist() if i >= 0}
    leaves = set(route.winners[h, 0].tolist())
    assert len(leaves) == 4 and min(leaves) >= 0

    # A child enters only if its parent survived or straddles the remote cut.
    kept, nodes = [], []
    total = torch.zeros_like(p)
    approx_logits, approx_values = [logits[cut:]], [val[cut:]]
    for level in reversed(levels):
        n = level.size
        candidates = [2*i+j for i in kept for j in (0, 1)]
        if (cut//n) % 2:
            candidates.append(cut//n-1)
        scores = {i: float((level.k[h, i]*query).sum()/8) for i in candidates}
        ordered = sorted(candidates, key=lambda i: (-scores[i], i))
        kept = ordered[:4]
        assert set(ordered[4:]) == {i for width, i in dropped if width == n}
        for i in ordered:
            start = n*i
            sl = slice(start, start+n)
            mode = 'summary' if i not in kept else 'exact' if n == 32 else 'split'
            item = dict(start=start, n=n, mode=mode, score=scores[i],
                        logfull=float(logits[sl].logsumexp(0)), mass=float(p[sl].sum()),
                        key=level.k[h, i, :4].tolist(), value=level.v[h, i, :4].tolist())
            nodes.append(item)
            if mode == 'split':
                continue
            total[sl] += 1
            if mode == 'summary':
                approx_logits.append((level.k[h, i] @ query/8 + math.log(n)).view(1))
                approx_values.append(level.v[h, i:i+1])
            else:
                approx_logits.append(logits[sl])
                approx_values.append(val[sl])
    assert set(kept) == leaves and len(nodes) == int(route.visits[h, 0])
    assert (total[:cut] == 1).all() and (total[cut:] == 0).all()
    logweights = torch.cat(approx_logits)
    prediction = logweights.softmax(0) @ torch.cat(approx_values)
    torch.testing.assert_close(prediction, y[h, 0], atol=1e-5, rtol=1e-5)
    return dict(cut=cut, remote=float(p[:cut].sum()), nodes=nodes)


@torch.inference_mode()
def inspect(out, cache, archive):
    scores = study.load(out/'verified.json')
    assert scores['methods'] == list(study.METHODS)
    raw = study.inputs(cache, archive)
    model = study.frozen(archive, 1461)
    views = []
    for i in range(15, 128, 16):
        t = 4111 + 32*i
        # Fresh causal pass per query, with no bytes beyond the selected position.
        prefix = torch.as_tensor(raw[:t+1], device='cuda')
        layer = list(study.dense_heads(model, prefix))[2]
        pos = torch.tensor([t], device='cuda')
        heads = [example(*layer, pos, h) for h in range(4)]
        views.append(dict(pos=t, heads=heads))
    result = {s: scores['seeds'][s]['overall'] for s in ('1461', '1462')}
    return dict(raw=raw[:views[-1]['pos']+1].tolist(), views=views, results=result)


def main(out, cache, archive):
    payload = json.dumps(inspect(out, cache, archive), separators=(',', ':'), allow_nan=False)
    doc = PAGE.replace('/*DATA*/', payload.replace('<', r'\u003c'))
    (out/'comparison.html').write_text(doc, encoding='utf-8')


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>How a summary token works · F174</title>
<style>
:root{--bg:#f4f5ef;--ink:#172f36;--sub:#49616a;--line:#d7dfda;--teal:#006d62;--sand:#faf0d7;--copper:#93470d;--card:#fff;--mono:ui-monospace,Consolas,"Liberation Mono",monospace}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif}
main{width:min(1110px,93%);margin:32px auto 64px}
h1,h2,p{margin:0}
h1{font:normal clamp(34px,5vw,56px)/1.08 Georgia,serif;letter-spacing:-.035em;margin:9px 0 14px}
h2{font-size:19px;line-height:1.25;letter-spacing:-.015em;margin-bottom:7px}
header>p{max-width:79ch}
.kicker{font:600 12px/1.45 var(--mono);letter-spacing:.09em;color:var(--teal);text-transform:uppercase}
small,.small{font-size:14px;color:var(--sub)}
.panel{border-radius:14px;border:1px solid var(--line);background:var(--card);padding:20px 22px;min-width:0}
.query{margin:21px 0 14px;display:grid;grid-template-columns: minmax(0,1fr) auto;align-items:center;gap:18px}
#prefix{font:15px/1.5 var(--mono);overflow-wrap:anywhere;margin-top:6px;white-space:pre-wrap}
mark{color:var(--ink);background:#fee089;padding:1px 2px}
.controls,.legend,.row{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
label{display:flex;flex-direction:column;gap:3px}
select,button{font:inherit;cursor:pointer;color:inherit;border:1px solid #b8c7c4;border-radius:7px;background:white;padding:7px 10px}
select{font-size:15px;color:var(--ink);font-weight:600}
:focus-visible{outline:3px solid #2d5aab;outline-offset:3px}
.layout{display:grid;grid-template-columns:1.25fr 1fr;gap:14px;margin-bottom:14px}
#strip{display:flex;position:relative;margin:19px 0 5px}
#strip button{border-radius:0;border:none;box-shadow:inset 1px 0 #fff8;padding:0;min-width:0;height:34px}
#marker{position:absolute;top:-8px;height:5px;background:#182a39;border-radius:3px;pointer-events:none}
.summary{background:#ecd5a3;color:#593508}
.exact{background:var(--teal);color:white}
.split{background:#c9ddeb;color:#1d3a57}
.local{background:#37485f;color:white}
#strip .local{height:34px}
.legend{font-size:13px;margin:12px 0 6px;gap:10px 16px;color:var(--sub)}
.legend span:before{content:"";display:inline-block;width:11px;height:11px;margin-right:5px;border-radius:2px;background:var(--swatch)}
.row{justify-content:space-between;gap:6px}
hr{border:0;border-top:1px solid var(--line);margin:16px 0}
#depth,#passage{max-width:100%;padding:6px}
#passage{font-size:14px;margin-top:8px;width:100%}
#choices{display:grid;grid-template-columns:repeat(3,1fr);gap:7px;margin:12px 0}
#choices button{padding:9px 4px;font:600 13px var(--mono);border:1px solid transparent}
#choices button[aria-pressed=true]{box-shadow:0 0 0 2px white,0 0 0 4px var(--ink)}
#choices button:hover,#strip button:hover{filter:brightness(.92)}
#choices span{font:12px/1.4 system-ui,sans-serif;display:block;margin-top:2px}
#advance{background:#173941;color:white;border:none;padding:7px 12px;font-size:14px}
#advance[hidden]{display:none}
#snippet{font:14px/1.5 var(--mono);margin:12px 0;background:#f4f6f4;padding:12px;border-radius:8px;white-space:pre-wrap;max-height:113px;overflow:auto;overflow-wrap:anywhere}
.math{font:14px/1.55 var(--mono);background:var(--sand);padding:12px;border-radius:8px;margin:12px 0}
#means{display:block;margin:4px 0 8px;font:13px/1.55 var(--mono);overflow-wrap:anywhere}
#inspection{font-size:14px}
#inspection h2{margin-top:7px}
#mass{margin:12px 0 0;font-size:15px}
#mass strong{color:var(--teal)}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{padding:8px 2px;border-bottom:1px solid var(--line);text-align:right}
th:first-child,td:first-child{text-align:left}
tr.focus{color:var(--teal);font-weight:700}
.results{display:grid;grid-template-columns:1fr 1fr;gap:30px;margin:15px 0}
caption{text-align:left;color:var(--sub);font-weight:600}
summary{cursor:pointer;color:var(--teal)}
details{margin-top:10px}
@media(max-width:850px){
.layout,.results{grid-template-columns:1fr;gap:13px}
.query{grid-template-columns:1fr;gap:12px}
main{margin-top:20px}
.panel{padding:16px}
#choices button{padding:9px 0;font-size:12px}
#prefix{font-size:14px}
body{font-size:15px}}
@media(max-width:400px){#choices{grid-template-columns:repeat(2,1fr)}}
</style>
</head>
<body><main>
<header>
<div class="kicker">F174 &nbsp; / &nbsp; TinyStories &nbsp; / &nbsp; Frozen attention</div>
<h1>How a summary token works</h1>
<p>Each head averages the <b>keys</b> and <b>values</b> of neighboring bytes separately.
One pair of vectors can stand in for a whole passage. The query decides which passages to open for a closer look.</p>
</header>
<section class="query panel">
<div><div class="kicker">Layer 3 · Seed 1461 · End of the visible text</div>
<div id="prefix"></div></div>
<div class="controls">
<label class="small">Query byte<select id="position"></select></label>
<label class="small">Head<select id="head"><option>1</option><option>2</option><option>3</option><option>4</option></select></label>
</div></section>
<div class="layout">
<section class="panel">
<h2>Which bytes get a closer look?</h2>
<p class="small" id="counts"></p>
<div id="strip" aria-label="Visible history by byte position"></div>
<div class="row small"><span>0 · oldest</span><span id="right"></span></div>
<div class="legend"><span style="--swatch:#ecd5a3">Summary</span><span style="--swatch:#006d62">Exact leaf</span><span style="--swatch:#37485f">Always local</span></div>
<p id="mass"></p>
<select id="passage" aria-label="Inspect any retained interval"></select>
<hr>
<div class="row">
<h2>Follow the search</h2>
<label> <select id="depth" aria-label="Candidate size in bytes"></select></label>
</div>
<p class="small">Each tile starts at the byte shown. Candidates are ranked by the query’s score for their average key. At most four continue. Choose a tile or a passage above.</p>
<div id="choices"></div>
<div class="row"><div class="small" id="stage"></div>
<button id="advance">Open children ↓</button></div>
</section>
<section class="panel" id="inspection" aria-live="polite">
<div class="kicker" id="type"></div>
<h2 id="title"></h2>
<div id="snippet" tabindex="0"></div>
<p id="decision"></p>
<div class="math" id="formula"></div>
<p id="explanation"></p>
<details><summary>Inspect the averaged vectors</summary>
<p class="small">First four of 64 coordinates for this head. Each number is the average of that coordinate across the passage.</p>
<span id="means"></span>
<p class="small">Q is the current query. The head divides each dot product by √64, or 8. For the full group score, exponentiate each byte’s score, sum those weights, then take the natural logarithm. Pooling also replaces the original weighted blend of values with their simple average.</p>
</details>
</section>
</div>
<section class="panel">
<h2>Did the summaries help?</h2>
<p>Keeping one summary per skipped passage cut the error in the head output on both starts. The search itself gained less than five percentage points of coverage over opening the four most recent remote leaves. The target was ten points.</p>
<div class="results" id="tables"></div>
<p class="small"><b>Coverage</b> measures the fraction of distant attention landing on the four opened leaves. The ceiling uses a full scan to find the best possible four. <b>Error</b> is the relative RMS difference from the full head output. Lower is better.</p>
<hr>
<p class="small">Tables cover 65,536 queries per start across 32 validation rows, four layers and four heads. The explorer uses eight sampled positions from the first row. Byte indices start at zero. A space at the cursor is marked ␣. The history and queries come from a full-attention model. This diagnostic measures one attention operation at a time. It does not establish next-byte accuracy or speed.</p>
</section>
</main>
<script>
'use strict';
const data=/*DATA*/;
const $=id=>document.getElementById(id), pct=x=>(x*100).toFixed(2)+'%', num=x=>x.toFixed(3);
const raw=new Uint8Array(data.raw);
function text(a,b){return new TextDecoder().decode(raw.subarray(a,b))}
const actions={split:'Split',summary:'Summarize',exact:'Open all 32'};
let example, view, chosen, widths, final, current;
function candidates(n){return view.nodes.filter(x=>x.n===n)}
function select(x,focus=false){
 chosen=x;
 $('passage').value=String(final.indexOf(x));
 $('depth').value=x.n;
 let tiles=$('choices');
 tiles.replaceChildren();
 const list=candidates(x.n);
 for(const node of list){
   const b=document.createElement('button');
   b.className=node.mode;
   b.textContent=node.start;
   const action=document.createElement('span');
   action.textContent=actions[node.mode];
   b.append(action);
   b.setAttribute('aria-pressed',String(node===x));
   b.onclick=()=>select(node,true);
   tiles.append(b);
   if(focus && node===x)b.focus({preventScroll:true});
 }
 $('stage').textContent=list.length+' candidates · '+list.filter(z=>z.mode!=='summary').length+' kept';
 $('advance').hidden=x.mode!=='split';
 $('type').textContent=({summary:'One summary',split:'Branch selected',exact:'Exact leaf'})[x.mode]+' · Rank '+(1+list.indexOf(x))+' of '+list.length;
 $('title').textContent='Bytes '+x.start+'–'+(x.start+x.n-1);
 $('snippet').textContent=text(x.start,x.start+x.n);
 $('snippet').scrollTop=0;
 $('marker').style.left=(100*x.start/current)+'%';
 $('marker').style.width=(100*x.n/current)+'%';
 const l=Math.log(x.n), est=x.score+l;
 const rule={summary:'The head reads one averaged key and one averaged value for these '+x.n+' bytes.',
 split:'The two halves compete at the next level. This parent contributes no additional vote.',
 exact:'The head reads 32 separate key and value pairs here. Their individual scores determine the output.'};
 $('decision').textContent=rule[x.mode]+' Full attention gave this passage '+pct(x.mass)+' of its total weight.';
 $('formula').replaceChildren();
 for(const line of ['Q · mean(K) / 8 = '+num(x.score),
    (x.mode==='summary'?'Summary':'If pooled')+' = '+num(x.score)+' + ln('+x.n+') = '+num(est),
    'Full group score = '+num(x.logfull)]){
   const p=document.createElement('div');p.textContent=line;$('formula').append(p);
 }
 $('explanation').textContent='Adding ln('+x.n+') gives this group the weight of '+x.n+' identical votes. Here the original scores varied. Together their unnormalized weight is '+Math.exp(x.logfull-est).toFixed(2)+'× the pooled estimate.';
 $('means').replaceChildren();
 for(const [name,vec] of [['K',x.key],['V',x.value]]){
   const p=document.createElement('p');p.textContent=name+'  ['+vec.map(num).join(', ')+', …]';$('means').append(p);
 }
}
function load(){
 example=data.views[Number($('position').value)];
 view=example.heads[Number($('head').value)-1];
 current=example.pos+1;
 final=view.nodes.filter(x=>x.mode!=='split').sort((x,y)=>x.start-y.start);
 const opened=final.filter(x=>x.mode==='exact');
 const part=opened.reduce((s,x)=>s+x.mass,0)/view.remote;
 widths=Array.from(new Set(view.nodes.map(x=>x.n)));
 $('depth').replaceChildren(...widths.map(n=>new Option(n+' bytes',n)));
 $('right').textContent=example.pos+' · query';
 const mark=document.createElement('mark');
 mark.textContent=text(current-1,current).replace(' ','␣');
 $('prefix').replaceChildren('…'+text(current-113,current-1),mark);
 $('counts').textContent='From '+view.cut+' distant bytes this head opens four 32-byte leaves and keeps '+(final.length-4)+' summaries. The latest '+(current-view.cut)+' bytes stay exact.';
 $('mass').innerHTML='The four opened leaves capture <strong>'+pct(part)+'</strong> of distant attention in the full model.';
 const strip=$('strip'); strip.replaceChildren();
 $('passage').replaceChildren(new Option('Inspect a passage…',-1),...final.map((x,i)=>new Option(
    (x.mode==='exact'?'Exact leaf':'Summary')+' · bytes '+x.start+'–'+(x.start+x.n-1),i)));
 $('passage').options[0].disabled=true;
 for(const x of final){
   const b=document.createElement('button');
   b.className=x.mode;
   b.title=(x.mode==='exact'?'Exact':'Summary')+' · bytes '+x.start+'–'+(x.start+x.n-1);
   b.setAttribute('aria-label',b.title);
   b.style.flex=String(x.n);
   b.onclick=()=>select(x);
   strip.append(b);
 }
 const local=document.createElement('div');
 local.className='local';local.style.flex=String(current-view.cut);
 local.title='Local bytes '+view.cut+'–'+(current-1);
 const flag=document.createElement('div');flag.id='marker';
 strip.append(local,flag);
 // Start with the widest collapsed passage. Keep the first by position on ties.
 select(final.filter(x=>x.mode==='summary').sort((a,b)=>b.n-a.n)[0]);
}
$('passage').onchange=()=>select(final[Number($('passage').value)]);
$('depth').onchange=()=>select(candidates(Number($('depth').value))[0]);
$('advance').onclick=()=>select(candidates(chosen.n/2).find(x=>x.start>=chosen.start && x.start<chosen.start+chosen.n));
$('position').replaceChildren(...data.views.map((r,i)=>new Option(r.pos,i)));
$('position').onchange=$('head').onchange=load;
for(const [seed,o] of Object.entries(data.results)){
 const t=document.createElement('table');
 t.innerHTML='<caption>Seed '+seed+'</caption><thead><tr><th>Read</th><th>Coverage</th><th>Error</th></tr></thead>';
 const body=t.createTBody();
 for(const [k,label] of [['Recent','Recent'],['Mean','Search'],['Summaries','Search + summaries'],['Mass','Coverage ceiling']]){
  const row=body.insertRow(); if(k==='Summaries')row.className='focus';
  for(const a of [label,pct(o[k].coverage),pct(o[k].rrmse)])row.insertCell().textContent=a;
 }
 $('tables').append(t);
}
load();
</script>
</body>
</html>
"""


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
