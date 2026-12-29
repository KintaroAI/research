"""Local progress report for F165–F172. Never read training data or modify a fit."""
import argparse
import datetime
import html
import json
from pathlib import Path
import statistics
from zipfile import ZipFile, ZIP_DEFLATED

RUNS = {
    165: ('001_cost', 'Speed and wiring', 'Follow a bundle through all 16 projections and compare identical 4090 steps.'),
    166: ('001_stories', 'Matched widths', 'Compare learning curves, held-out loss and 64 generated continuations.'),
    167: ('001_budget', 'Similar model sizes', 'Compare the wider models against narrower Dense readers on the same GPU.'),
    168: ('001_names', 'Earlier names', 'Test whether changing one earlier name changes the next choice in both directions.'),
    169: ('001_groups', 'Larger groups', 'Double the channels per group and compare two schedules for changing partners.'),
    170: ('001_transfer', 'Unfamiliar spellings', 'Replace Lily and Lucy with invented names in 225 matched passages.'),
}
OPTIONAL_RUNS = {
    171: ('001_latency', 'Cached inference', 'Compare reading 511 bytes with one more byte using stored keys and values.'),
    172: ('001_neighbors', 'Cached speed at similar quality', 'Compare Cycle256 with Dense 768 on both starts, including smaller and larger Dense controls.'),
}
LABELS = {1024: 'RTX 3090', 2048: 'RTX 4090'}
SEEDS = (1461, 1462)
ARM = ('Dense', 'Butterfly', 'Cycle', 'Fixed')


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def task_plan(run, wide):
    if run == 166:
        return [(wide, arm) for arm in ARM]
    if run == 167:
        return [(w, 'Dense') for w in ((384, 512) if wide == 1024 else (512, 768, 1024))]
    return [(wide, 'Cycle256'), (wide, 'Layer256')]


def live_fits(run, root, wide):
    verified = root/'verified.json'
    if verified.is_file():
        return read(verified)['widths'][str(wide)]['fits']
    result = {}
    for width, arm in task_plan(run, wide):
        folder = root/str(wide)
        if run == 167:
            folder /= str(width)
        for seed in SEEDS:
            key = f'{arm}-{seed}'
            label = f'Dense{width}-{seed}' if run == 167 else key
            p = folder/(key+'.json')
            if not p.exists():
                p = folder/'progress.json'
                if not p.exists():
                    continue
            row = read(p)
            if (row['width'], row['arm'], row['seed']) != (width, arm, seed):
                continue
            if row['status'] == 'complete' and row['report'] is None:
                row['status'] = 'scoring'
            result[label] = row
    return result


def cell(fit):
    if not fit:
        return '<td class="low">Queued</td>'
    if fit.get('report'):
        score = fit['report']['bpb']
        sec = fit['history'][-1]['seconds']
        return f'<td><b>{score:.4f}</b> · {sec:.0f}s</td>'
    status, n = fit['status'], fit['step']
    if status == 'running':
        return f'<td><progress value="{n}" max="20000"></progress> {n:,} steps</td>'
    return '<td>'+html.escape(status)+'</td>'


def table(run, root):
    rows, count, total = [], 0, 0
    for wide, label in LABELS.items():
        found = live_fits(run, root, wide)
        for width, arm in task_plan(run, wide):
            key = 'Dense'+str(width) if run == 167 else arm
            fits = [found.get(f'{key}-{s}') for s in SEEDS]
            available = [a for a in fits if a and a.get('report')]
            count, total = count+len(available), total+len(fits)
            metrics = '—'
            if len(available) == 2:
                loss = statistics.mean(f['report']['bpb'] for f in available)
                speed = statistics.mean(f['history'][-1]['seconds'] for f in available)
                metrics = f'{loss:.4f} · {speed:.0f}s'
            rows.append(f'<tr><th>{arm} {width:,}</th><td>{label}</td>'+
                        ''.join(cell(fit) for fit in fits)+f'<td>{metrics}</td></tr>')
    tag = 'Verified' if (root/'verified.json').is_file() else 'Preliminary'
    return f"""<div class="label">{tag} · {count} / {total} fits scored</div>
    <div class="scroll"><table><thead><tr><th>Reader</th><th>GPU</th><th>Start 1461</th><th>Start 1462</th><th>Mean</th>
    </tr></thead><tbody>{''.join(rows)}</tbody></table></div>"""


def scatter(roots):
    """Plot completed, independently scored checkpoints from one device at a time."""
    cards, devices = {}, {}
    for run in (166, 167, 169):
        path = roots[run]/'verified.json'
        if not path.is_file():
            continue
        widths = read(path)['widths']
        for wide, gpu in LABELS.items():
            group = widths[str(wide)]
            if (gpu not in group['device']['name'] or
                    devices.setdefault(gpu, group['device']) != group['device']):
                raise ValueError(f'F{run} has a different device for {gpu}')
            for width, arm in task_plan(run, wide):
                key = f'Dense{width}' if run == 167 else arm
                values, params = {}, None
                for seed in SEEDS:
                    fit = group['fits'].get(f'{key}-{seed}')
                    if not fit or fit['status'] != 'complete':
                        continue
                    if ((fit['arm'], fit['width'], fit['seed'], fit['step']) != (arm, width, seed, 20000)
                            or params not in (None, fit['parameters'])):
                        raise ValueError(f'F{run} has mismatched scores for {key}-{seed}')
                    params = fit['parameters']
                    values[seed] = [fit['seconds'], fit['report']['bpb']]
                if len(values) == 2:
                    values['mean'] = [statistics.mean(v) for v in zip(*values.values())]
                if values:
                    cards.setdefault(gpu, []).append(dict(name=f'{arm} {width:,}', run=run,
                                                          parameters=params, values=values))
    if not cards:
        return ''
    data = json.dumps(cards, separators=(',', ':'), allow_nan=False)
    return SCATTER.replace('__CARDS__', data)


def joined_results(roots):
    """Join the 4090 readers by checkpoint, including the one-start cache timing."""
    if 171 not in roots or not (roots[171]/'verified.json').exists():
        return ''
    v = {i:read(roots[i]/'verified.json') for i in (166,167,169,170,171)}
    setup = read(roots[171]/'setup.json')
    rows = []
    for run, arm, label in [
        (167,'Dense512','Dense 512'), (166,'Dense','Dense 2,048'),
        (166,'Fixed','Fixed'), (166,'Cycle','Cycle'),
        (166,'Butterfly','Butterfly'), (169,'Cycle256','Cycle256'), (169,'Layer256','Layer256'),
    ]:
        name = arm + {166:'2048',167:'',169:'x2048'}[run]
        training = v[run]['widths']['2048']
        assert training['device'] == v[171]['device']
        fits = [training['fits'][f'{arm}-{s}'] for s in SEEDS]
        names = [v[170]['fits'][f'{name}-{s}'] for s in SEEDS]
        assert [a['checkpoint'] for a in fits] == [a['sha'] for a in names]
        assert fits[0]['checkpoint'] == setup['checkpoints'][name]
        timing = v[171]['summary']['models'][name]
        loss = statistics.mean(f['report']['bpb'] for f in fits)
        seconds = statistics.mean(f['seconds'] for f in fits)
        def solved(key):
            return ' / '.join(str(r[key]['stats'][0]['both']) for r in names)
        rows.append(f"""<tr><th>{label}</th><td>{fits[0]['parameters']/1e6:.2f}M</td>
          <td>{loss:.4f}</td><td>{seconds:.0f}</td><td>{solved('familiar')}</td>
          <td>{solved('invented')}</td><td>{timing['prefill']['ms']:.3f}</td>
          <td>{timing['decode']['ms']:.3f}</td></tr>""")
    return f"""<section id="joined"><div class="label">RTX 4090 · Matched checkpoints</div>
      <h2>How much does each skill cost?</h2>
      <p>All models except Dense 512 have width 2,048. Training columns average the two starts.
      Name columns count stories out of 225 where changing the first name changed the answer correctly
      in both directions. Each cell shows start 1461 / 1462.</p>
      <div class="scroll"><table><thead><tr><th>Model</th><th>Weights</th><th>Bits/byte</th>
      <th>Train s</th><th>Familiar ↑</th><th>Invented ↑</th><th>Prefix ms</th><th>Cached ms</th></tr>
      </thead><tbody>{''.join(rows)}</tbody></table></div>
      <p>Inference timings use start 1461 and batch one. Prefix reads 511 bytes.
      Cached processes one more byte using the previous keys and values. See F171 for timings by round.</p>
      </section>"""


def compact_comparison(roots):
    """Use the timing study with both starts for this matched-quality comparison."""
    if 172 not in roots or not (roots[172]/'verified.json').is_file():
        return ''
    v = read(roots[172]/'verified.json')
    hashes = read(roots[172]/'setup.json')['checkpoints']
    rows = []
    for run, arm, label, title in (
        (167, 'Dense512', 'Dense512', 'Dense 512'),
        (167, 'Dense768', 'Dense768', 'Dense 768'),
        (167, 'Dense1024', 'Dense1024', 'Dense 1,024'),
        (169, 'Cycle256', 'Cycle256x2048', 'Cycle256 at 2,048'),
    ):
        training = read(roots[run]/'verified.json')['widths']['2048']
        assert training['device'] == v['device']
        fits = [training['fits'][f'{arm}-{seed}'] for seed in SEEDS]
        assert [f['checkpoint'] for f in fits] == [hashes[f'{label}-{s}'] for s in SEEDS]
        gap = statistics.mean(f['report']['bpb'] for f in fits)
        elapsed = statistics.mean(f['seconds'] for f in fits)
        times = [v['times'][f'{label}-{s}'] for s in SEEDS]
        prefix, step = [statistics.mean(t[op] for t in times) for op in ('prefill','decode')]
        rows.append(f'<tr><th>{title}</th><td>{fits[0]["parameters"]/1e6:.2f}M</td>'
                    f'<td>{gap:.4f}</td><td>{elapsed:.1f}</td>'
                    f'<td>{prefix:.3f}</td><td>{step:.3f}</td></tr>')
    return f"""<section id="compact"><div class="label">RTX 4090 · Two-start means · F167, F169, F172</div>
    <h2>What if we simply narrow the model?</h2>
    <p>Compare Dense 768 with Cycle256 at similar prediction quality.
    Training used the same bytes in the same order within each start.
    Inference reads 511 bytes, then processes one more byte with the previous keys and values saved.</p>
    <div class="scroll"><table><thead><tr><th>Model</th><th>Weights</th><th>Bits/byte</th>
    <th>Train s</th><th>Prefix ms</th><th>Cached ms</th></tr></thead>
    <tbody>{''.join(rows)}</tbody></table></div>
    <p><small>Cycle256 changes partners at every projection in groups of 256 channels.
    Dense mixes all channels. Timings exclude sampling and transfers.</small></p></section>"""


def landing(out, roots, final):
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%d %b %Y · %H:%M UTC')
    cards = []
    links = []
    available = RUNS | {k: v for k, v in OPTIONAL_RUNS.items() if k in roots and
                        all((roots[k]/f).is_file() for f in ('verified.json', 'comparison.html'))}
    for run, (name, title, caption) in available.items():
        root = roots[run]
        page = root/'comparison.html'
        section = ''
        if page.exists() and (root/'verified.json').exists():
            href = f'../llm-fundamentals/exp_{run:05d}/{name}/comparison.html'
            links.append((page, href.removeprefix('../')))
            section = f'<a href="{href}">{title} ↗</a>'
        else:
            section = title
        body = ''
        if run in (166, 167, 169) and (root/'setup.json').exists():
            body = table(run, root)
        if run == 165 and (root/'verified.json').exists():
            ratios = read(root/'verified.json')['widths']['2048']['ratios']
            body = '<div class="label">Verified · Width 2,048 · RTX 4090</div><div class="rates">'
            for arm in ('Butterfly', 'Cycle', 'Fixed'):
                value = ratios['Dense/'+arm]['overall']
                body += f'<span>{arm} <b>{value:.2f}×</b> Dense throughput</span>'
            body += '</div>'
        if run == 168 and (root/'verified.json').exists():
            comp = read(root/'verified.json')['widths']['2048']['comparison']
            rows = [f"Start {p['seed']} · Cycle {p['cycle']}/116 and Dense {p['dense']}/116" for p in comp['pairs']]
            body = '<div class="label">Verified · 256–511 byte gaps · Width 2,048</div>'+'<br>'.join(rows)
        if run == 170 and (root/'verified.json').exists():
            fits = read(root/'verified.json')['fits']
            rows = []
            for seed in SEEDS:
                fit = fits[f'Cycle2048-{seed}']
                familiar, invented = (fit[key]['stats'][0]['both'] for key in ('familiar', 'invented'))
                rows.append(f'Start {seed} · Familiar {familiar}/225 and invented {invented}/225')
            body = '<div class="label">Verified · Cycle 2,048 · Both versions correct</div>'+'<br>'.join(rows)
        cards.append(f'<section><h2><small>F{run}</small> {section}</h2><p>{caption}</p>{body}</section>')
    summary = 'Final comparisons' if final else 'In progress · Reload for the latest results'
    sections = compact_comparison(roots)+scatter(roots)+joined_results(roots)+''.join(cards)
    text = PAGE.replace('STAMP', stamp).replace('STATE', summary).replace('SECTIONS', sections)
    out.parent.mkdir(exist_ok=True, parents=True)
    tmp = out.with_suffix('.partial')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(out)
    if final:
        assert len(links) == len(available)
        with ZipFile(out.parent.with_suffix('.zip'), 'w', compression=ZIP_DEFLATED) as archive:
            archive.write(out, out.parent.name+'/index.html')
            for source, name in links:
                archive.write(source, name)


SCATTER = r"""
<section id="trade">
<style>
#trade .controls,#trade .info{display:flex;align-items:center;gap:8px 14px;flex-wrap:wrap}
#trade .controls{justify-content:space-between;margin-bottom:10px}
#trade h2{margin:0}#trade button,#trade select{color:#172f3a;font:600 14px system-ui;
 background:white;cursor:pointer;border:1px solid #cddad9;border-radius:7px;padding:7px 9px}
#trade :focus-visible{outline:3px solid #ec9439;outline-offset:2px}
#trade .grid{display:grid;grid-template-columns:minmax(0,1fr) 205px;gap:12px;align-items:center}
#trade svg{width:100%;height:280px;display:block;font:12px system-ui;fill:#4d6472}
#trade g{cursor:pointer}#trade g text,#trade path{pointer-events:none}#trade .key{display:grid;gap:3px}
#trade button{text-align:left;padding:3px 6px;border-color:transparent;font-size:13px}
#trade button:hover{background:#eff4f1}
#trade button[aria-pressed=true]{border-color:#bd661f;background:#fff5e8}
#trade button span{display:inline-block;text-align:center;border-radius:50%;width:20px;line-height:20px;
 color:white;font-size:12px;font-weight:700;margin-right:6px}
#trade .info{background:#eff5f5;padding:10px 14px;border-radius:10px;font-size:14px;
 font-variant-numeric:tabular-nums;margin-top:10px;justify-content:space-between}
#trade p{font-size:14px;color:#4d6472;margin:9px 0 0;max-width:100ch}
@media(max-width:750px){#trade .grid{grid-template-columns:minmax(0,1fr);gap:7px}
 #trade .key{grid-template-columns:repeat(auto-fit,minmax(min(154px,100%),1fr))}
 #trade svg{height:248px}#trade .info{gap:4px 10px}}
@media(max-width:420px){#trade .key{grid-template-columns:repeat(2,minmax(0,1fr))}
 #trade button{font-size:12px;padding:3px 2px}#trade button span{margin-right:3px}}
</style>
<div class="controls"><h2>Training time and prediction quality</h2>
<div><select aria-label="GPU" id="gpu"></select>
<select aria-label="Training start" id="start"><option value="mean">Mean of both starts</option>
<option value="1461">Start 1461</option><option value="1462">Start 1462</option></select></div></div>
<div class="grid"><svg id="plot" role="img" aria-label="Held-out loss against training seconds"></svg>
<div class="key" id="key" aria-label="Select a reader"></div></div>
<div class="info" aria-live="polite" id="info"></div>
<p>Lower left is better. Select a point or model for its scores. <b>Teal marks the frontier</b> among verified
fits on this GPU. A reader joins it when no other reader improves one measure without worsening the other.
Small gaps can reflect timing or training variation. The axes rescale with the selection.</p>
<script>
(()=>{
const cards=__CARDS__, el=id=>document.getElementById(id)
const svg=el('plot'),key=el('key'),gpu=el('gpu'),start=el('start')
let selected='Cycle 2,048', rows=[]
for(const id of ['RTX 4090','RTX 3090'])if(cards[id])gpu.add(new Option(id,id))
function draw(){
 const w=svg.clientWidth,h=svg.clientHeight
 if(!rows.length||!w){svg.innerHTML='';return}
 const left=45,right=w-24,top=35,bottom=h-39
 const times=rows.map(r=>r.t),scores=rows.map(r=>r.b)
 const hi=Math.max(...times)*1.04,lo=Math.min(...scores)-.015,cap=Math.max(...scores)+.015
 const x=t=>left+(right-left)*t/hi, y=b=>top+(bottom-top)*(cap-b)/(cap-lo)
 let chart='<text x="0" y="14">Held-out bits per byte</text><text text-anchor="middle" x="'+
  ((left+right)/2)+'" y="'+(h-3)+'">Training seconds</text>'
 for(let i=0;i<=4;i++){
  const v=lo+i*(cap-lo)/4,t=i*hi/4
  chart+='<path d="M'+left+' '+y(v)+'H'+right+' M'+x(t)+' '+top+'V'+bottom+'" stroke="#e0e8e9"/>'+
    '<text x="'+(left-6)+'" y="'+(y(v)+4)+'" text-anchor="end">'+v.toFixed(3)+'</text>'+
    '<text x="'+x(t)+'" y="'+(bottom+16)+'" text-anchor="middle">'+Math.round(t)+'</text>'
 }
 const frontier=rows.filter(r=>r.front).sort((a,b)=>a.t-b.t)
 chart+='<path d="'+frontier.map((r,i)=>i?'H'+x(r.t)+' V'+y(r.b):'M'+x(r.t)+' '+y(r.b)).join(' ')+
  '" fill="none" stroke="#82b8af" stroke-width="2" stroke-dasharray="5 4"/>'
 // Keep every dot at the measured coordinates. Offset only colliding labels.
 const used=[]
 let badges=''
 for(const [i,r] of rows.entries()){
  const a=x(r.t),b=y(r.b)
  let u=a,v=b
  search:for(let k=0;k<6;k++)for(let j=0;j<12;j++){
   const t=a+24*k*Math.cos(Math.PI*j/6),s=b+24*k*Math.sin(Math.PI*j/6)
   if(t<left+9||t>right+10||s<top-4||s>bottom-7)continue
   if(used.some(([p,q])=>Math.hypot(p-t,q-s)<24))continue
   if(k&&rows.some(d=>Math.hypot(x(d.t)-t,y(d.b)-s)<13))continue
   u=t;v=s;break search
  }
  used.push([u,v])
  chart+='<path d="M'+a+' '+b+' L'+u+' '+v+'" stroke="'+r.color+'"/>'+
   '<circle data-i="'+i+'" cx="'+a+'" cy="'+b+'" r="3" fill="'+r.color+'"/>'
  badges+='<g data-i="'+i+'"><title>'+r.name+' · '+r.t+'s · '+r.b+' bits/byte</title>'+
   '<circle cx="'+u+'" cy="'+v+'" r="10" fill="'+r.color+'" stroke="'+
   (r.name===selected?'#ec9439':'white')+'" stroke-width="2.5"/>'+
   '<text x="'+u+'" y="'+(v+4)+'" text-anchor="middle" fill="white" font-weight="700">'+(i+1)+'</text></g>'
 }
 svg.innerHTML=chart+badges
}
function select(i){
 const r=rows[i]
 selected=r.name
 for(const [j,b] of [...key.children].entries())b.setAttribute('aria-pressed',i===j)
 el('info').innerHTML='<strong>F'+r.run+' · '+r.name+'</strong><span>'+r.parameters.toLocaleString('en-US')+
  ' parameters</span><span>'+r.t.toFixed(3)+' s</span><span>'+r.b.toFixed(6)+' bits/byte</span>'+
  (r.front?'<b>On frontier</b>':'<span>Off frontier</span>')
 draw()
}
function refresh(){
 rows=cards[gpu.value].filter(r=>r.values[start.value]).map(r=>{
  const [t,b]=r.values[start.value];return {...r,t,b}
 })
 key.replaceChildren()
 if(!rows.length){el('info').textContent='No completed fits for this selection.';draw();return}
 rows.forEach((r,i)=>{
  r.front=!rows.some(d=>d.t<=r.t&&d.b<=r.b&&(d.t<r.t||d.b<r.b))
  r.color=r.front?'#087464':'#5f7087'
  const button=document.createElement('button')
  button.innerHTML='<span style="background:'+r.color+'">'+(i+1)+'</span>'+r.name
  button.onclick=()=>select(i);key.append(button)
 })
 const match=rows.findIndex(r=>r.name===selected)
 select(match<0?Math.max(0,rows.findIndex(r=>r.name.split(' ')[0]===selected.split(' ')[0])):match)
}
svg.onclick=e=>{const g=e.target.closest('[data-i]');if(g)select(Number(g.dataset.i))}
gpu.onchange=start.onchange=refresh
refresh();new ResizeObserver(draw).observe(svg)
})()
</script></section>"""


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Crossed channels · TinyStories</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eff4f1;color:#172f3a;font:16px/1.55 system-ui,sans-serif}
main{max-width:1050px;margin:auto;padding:36px 20px}h1{font-size:clamp(34px,5vw,52px);letter-spacing:-.035em;line-height:1.13}
h1,h2,p{margin:0 0 .5em}h2{letter-spacing:-.02em}p{max-width:82ch}b,a{color:#08685d}
a{text-decoration:underline;text-decoration-color:#b0d4ce;text-underline-offset:4px}a:hover{color:#164f96}
section{margin:18px 0;padding:22px;background:white;border-radius:17px;border:1px solid #d5dfdd}
small,.low,footer{color:#4d6472}small{font-size:14px;margin-right:8px}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums}
th,td{padding:8px;white-space:nowrap;border-bottom:1px solid #e4ebe9}th:first-child{text-align:left;position:sticky;left:0;background:white}
tr:last-child td,tr:last-child th{border:0}tbody tr:nth-child(5)>*{border-top:2px solid #a8bbc1}
#joined tbody tr:nth-child(5)>*{border-top:0}#joined .scroll{margin:14px 0}
.label{font-size:13px;font-weight:750;color:#076556;margin:1em 0 .6em;letter-spacing:.04em;text-transform:uppercase}
.rates{display:flex;gap:16px 36px;flex-wrap:wrap}progress{accent-color:#087464;width:68px}
@media(max-width:620px){main{padding:18px 10px}section{padding:12px}th,td{font-size:14px;padding:8px 6px}h2{font-size:20px}}
</style><main>
<div class="label">STATE · STAMP</div>
<h1>Crossed channels with full attention</h1>
<p>Every reader sees all preceding bytes in its 512-byte context. What changes is which feature channels
can work together. Open a linked study to inspect the details.</p>
<p>Training tables show <b>held-out bits per byte</b> and seconds for 20,000 updates on 40.96 million target bytes.
Lower is better for both. Compare time only on the same GPU. The two starts use different initial weights and examples.</p>
SECTIONS
<footer>Four Transformer layers · 64 channels per head · Shared byte embedding and readout · Ordinary causal attention
throughout. Context cost remains quadratic. The open story tests give no estimate of performance at large language model scale.</footer>
</main></html>"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', type=Path, default=Path.home()/'data/research/llm-fundamentals')
    parser.add_argument('--scratch', type=Path)
    parser.add_argument('--final', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    roots = {i: (args.scratch/str(i) if args.scratch else args.store/f'exp_{i:05d}')/description[0]
             for i, description in (RUNS | OPTIONAL_RUNS).items()}
    landing(args.out or args.store.parent/'2026-12-29-channels/index.html', roots, args.final)
