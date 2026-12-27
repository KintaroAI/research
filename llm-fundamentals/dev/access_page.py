"""F100. Cross-case results, return timing and an offline explorer."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

PHASES = ('0','8','16','24')
MODES = ('fixed','adapt','full')
RULES = ('carry','reset','diffuse')
CUTS = (8,32,64,128)
LIMIT = .03


def write_rows(path, records):
    with path.open('w',newline='') as f:
        writer = csv.DictWriter(f,list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def costs(out,cases):
    rows,parts = [],[]
    for k,c in cases.items():
        with np.load(out/'backup'/(k+'.npz')) as traces:
            always = traces['always_G_cost']
            for r,a in c['arms'].items():
                row = dict(case=k,rule=r,online=a['online'],online_paid=a['paid'],
                           votes=a['votes'],enabled=a['enabled'],harmful=a['harmful'])
                for name in 'GSH':
                    row[name+'_paid'] = a[name+'_paid']
                    for cut,loss in zip(CUTS,a[name],strict=True):
                        row[name+str(cut)] = loss
                rows.append(row)
                if not r.startswith('check'):
                    continue
                excess = traces[r+'_G_cost']-always
                active = np.repeat(traces[r+'_G_active'],8,axis=1)
                before = ~np.maximum.accumulate(active,axis=1)
                delayed = ~before & ~active
                for i,first in enumerate(a['G_first']):
                    assert (first if first is not None else 128) == int(before[i].sum())
                    components = [float(np.where(mask[i],excess[i],0.).mean())
                                  for mask in (before,active,delayed)]
                    assert abs(sum(components)-excess[i].mean()) < 1e-12
                    parts.append(dict(case=k,phase=int(r[5:]),passage=i+1,first=first,
                                      voting_targets=int(active[i].sum()),
                                      before=components[0],voting=components[1],
                                      asleep_again=components[2],total=float(excess[i].mean())))
    write_rows(out/'activation.csv',rows)
    write_rows(out/'timing.csv',parts)
    return parts


def prior_table(out,prior):
    rows = []
    for k,c in prior.items():
        for mode in MODES:
            base = c[mode]['carry']
            for rule,r in c[mode].items():
                diff = r['G'][-1]-base['G'][-1]
                gap = r['G'][-1]-c['fixed']['carry']['G'][-1]
                same = r['G'][-1]-c['fixed'][rule]['G'][-1]
                new = r['H'][-1]-base['H'][-1]
                stream = r['online']-base['online']
                score = (diff < 0 and gap <= LIMIT) if not k.endswith('-H') else diff <= LIMIT
                measured = mode!='fixed' and rule!='carry'
                rows.append(dict(case=k,mode=mode,rule=rule,old=r['prior'][0],
                                 branch=r['prior'][2],gap=gap,same_rule_gap=same,
                                 G_change=diff,H_change=new,online_change=stream,
                                 passed=(score and max(new,stream)<=LIMIT) if measured else None,
                                 **{tag+str(n):v for tag in 'GH'
                                    for n,v in zip(CUTS,r[tag],strict=True)}))
    write_rows(out/'probability.csv',rows)
    return rows


def summary(cases,parts,rows):
    summary = {}
    for group in ('io','plain','repeat','all'):
        keep = [k for k,c in cases.items() if c['change']==group or group=='all']
        selected = [r for r in parts if r['case'] in keep]
        roll = dict(alternatives=len(selected),
                    never=sum(x['first'] is None for x in selected),
                    immediate=sum(x['first']==0 for x in selected),
                    median_first=float(np.median([x['first'] for x in selected if x['first'] is not None])),
                    decomposition={k:float(np.mean([x[k] for x in selected]))
                                   for k in ('before','voting','asleep_again','total')})
        for name in ('never','check','clock','always'):
            phases = PHASES if name in ('check','clock') else ('',)
            entries = [cases[k]['arms'][name+p] for k in keep for p in phases]
            # Sequences get equal weight. The exact same 32 returns recur across phases.
            curves = {skill:np.mean([a[skill] for a in entries],axis=0).tolist() for skill in 'GSH'}
            roll[name+'_results'] = dict(curves=curves,
                   online=float(np.mean([a['online'] for a in entries])),
                   paid=float(np.mean([a['paid'] for a in entries])/65536),
                   voting=float(np.mean([a['votes'] for a in entries])/65536),
                   visits={s:float(np.mean([a[s+'_paid'] for a in entries])/4096) for s in 'GSH'},
                   harmful=sum(a['harmful'] for a in entries),
                   enabled=sum(a['enabled'] for a in entries))
        summary[group] = roll
    for rule in ('reset','diffuse'):
        tests = [r for r in rows if r['mode']!='fixed' and r['rule']==rule]
        swaps = [r for r in tests if not r['case'].endswith('-H')]
        summary[rule] = dict(passed=sum(r['passed'] for r in swaps),
                             improved=sum(r['G_change']<0 for r in swaps),
                             same_rule_under=sum(r['same_rule_gap']<=LIMIT for r in swaps),
                             worst_online=max(r['online_change'] for r in tests),
                             worst_H=max(r['H_change'] for r in tests))
    return summary


def page(out):
    cases = json.loads((out/'backup'/'summary.json').read_text())['cases']
    prior = json.loads((out/'prior'/'summary.json').read_text())['cases']
    assert len(cases)==12 and len(prior)==6
    parts = costs(out,cases)
    rows = prior_table(out,prior)
    stats = summary(cases,parts,rows)
    (out/'counts.json').write_text(json.dumps(stats,allow_nan=False,indent=2)+'\n')
    print('Before, voting, asleep again', stats['io']['decomposition'])
    print('G verdicts',stats['reset'],stats['diffuse'])
    masks = {}
    for key in cases:
        with np.load(out/'backup'/(key+'.npz')) as z:
            masks[key] = {p:z['check'+p+'_G_active'].astype(int).tolist() for p in PHASES}
    data = dict(cases=cases,prior=prior,stats=stats,masks=masks)
    (out/'comparison.html').write_text(HTML.replace('@@DATA@@',json.dumps(data,allow_nan=False)))


HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>F100 · Calling back a stored skill</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#162d36;background:#f7f5ee;font:16px/1.52 system-ui}
main{margin:auto;max-width:1020px;padding:clamp(12px,4vw,44px)}
h1,h2{font:normal clamp(30px,5vw,54px)/1.08 Georgia,serif;letter-spacing:-.025em;margin:.5em 0}
h2{font-size:clamp(26px,4vw,38px)}h3{font-size:18px;margin:1.5em 0 .35em}p{max-width:78ch}
section{border-top:2px solid #204958;margin:2.2em 0;padding-top:1em}
small,aside{font-size:14px;color:#425866}strong,a{color:#005f59}
nav,.options,.legend{display:flex;flex-wrap:wrap;gap:12px 24px;align-items:center}
label{font-size:14px;font-weight:bold}select{padding:8px;background:#fffcf6;color:inherit;border:1px solid #9aadae;
font:inherit;display:block;border-radius:5px} .options{margin:1.4em 0}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
th,td{padding:8px;text-align:right;white-space:nowrap;border-bottom:1px solid #d0d5d1}
th{background:#203e4a;color:white}th:first-child,td:first-child{text-align:left}tbody tr{background:#fffefa}
tbody tr:hover{background:#eeebe0}.bad{color:#933014;font-weight:700}
#grid{display:grid;grid-template-columns:2em repeat(16,1fr);gap:2px;align-items:center;
font:12px/1.1 system-ui;font-variant-numeric:tabular-nums;text-align:center}
i{display:inline-block;background:#d8dfde;height:14px;border-radius:2px}
.legend i{width:16px;margin-right:6px;vertical-align:-2px}
i.on{background:#08756c}i.probe{background:#e9ac48}i.both{background:#08756c;border-bottom:4px solid #e9ac48}
.legend{font-size:13px;margin:.8em 0}.note{padding:.7em .9em;background:#e3eeea;border-left:4px solid #08756c}
@media(max-width:520px){#grid{font-size:10px;gap:1px}.legend{gap:6px 14px}}
</style><main>
<strong>F100 &nbsp; / &nbsp; REUSABLE PREDICTORS</strong>
<h1>Calling back a stored skill</h1>
<p>Can a predictor rejoin quickly after the spelling of the text changes?
We kept the predictions fixed and varied which models vote and how much weight each gets.
Lower loss is better. The tolerance is 0.03 bits per character.</p>
<nav><a href="#activation">Backup activity</a><a href="#history">Routing history</a>
<a href="activation.csv">Forecast counts</a><a href="timing.csv">Timing</a><a href="probability.csv">Probabilities</a></nav>
<p><small>SG learned Shakespeare then stories. GS reversed the order. G denotes the old GPT-4 stories,
S Shakespeare and H the newer GPT-3.5 stories. Each test starts 32 alternative passages from the same history.</small></p>
<section id="activation"><strong>01 &nbsp; / &nbsp; F98</strong>
<h2>When does the backup vote?</h2>
<p>Always lets the backup vote throughout. Never uses only the moving pair. Clock votes for
16 of every 32 targets. Check samples eight targets every 32 and lets the backup vote on the
next 32 when it wins by more than 0.03. Sleeping probes count toward cost.</p>
<div class="options">
<label>Earlier training<select id="order"><option>SG</option><option>GS</option></select></label>
<label>New stories<select id="change"><option value="io">i ↔ o</option>
<option value="plain">Plain</option><option value="repeat">Repeated z</option></select></label>
<label>G excerpts before H<select id="prefix"><option>20</option><option>40</option></select></label>
<label>Clock offset<select id="phase"><option>0</option><option>8</option><option>16</option><option>24</option></select></label>
<label>Test text<select id="visit"><option value="G">G · return</option><option value="S">S · return</option>
<option value="H">H · continue</option></select></label></div>
<div id="a"></div><p class="note" id="caption"></p>
<aside>Loss columns are cumulative through each target. Cost is the percentage of all possible backup
forecasts paid for on the incoming H stream and on the selected test. The verdict averages four offsets.</aside>
<h3>Check on all 32 returning G excerpts</h3>
<p>Each row is a separate return. Each square covers eight characters. Read left to right from the first character.
The display always shows G. Hover for the interval.</p>
<div class="legend"><span><i class="on"></i>Voting</span><span><i class="both"></i>Voting and checking</span>
<span><i class="probe"></i>Checking only</span><span><i></i>Asleep</span></div>
<div id="grid"></div><p id="timing"></p>
</section>
<section id="history"><strong>02 &nbsp; / &nbsp; F99</strong>
<h2>How much does the recent history matter?</h2>
<p>Carry keeps the router's probabilities. Reset knows when the test begins and restores the original
weights. Diffuse returns 1/32 of the way toward those weights after every target without a switch cue.</p>
<div class="options"><label>Training and spelling<select id="case"></select></label>
<label>Branch<select id="mode"><option value="adapt">Lock + vectors</option><option value="full">Full</option>
<option value="fixed">Frozen</option></select></label></div>
<div id="b"></div>
<p><small>Branch shows its vote before the first return. G costs compare to Frozen with Carry, the
original control. ΔH and Δstream compare each rule to Carry on the same branch. Red means above 0.03.</small></p>
<h3>G return cost above Frozen with Carry</h3><div id="curve"></div>
<p id="prior-note" class="note"></p>
</section>
<small>One seed. The same passages and histories appear in several comparisons. No predictor learned during this test.</small>
</main><script>
const data=@@DATA@@;
const el=id=>document.getElementById(id), v=id=>el(id).value;
const num=x=>x.toFixed(5), gap=x=>(x>=0?'+':'')+num(x), pct=x=>(x*100).toFixed(2)+'%';
function table(id,labels,rows){
 el(id).innerHTML='<div class="scroll"><table><thead><tr>'+labels.map(x=>'<th>'+x+'</th>').join('')+
 '</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td class="'+(String(x).startsWith('+')&&Number(x)>.03?'bad':'')+'">'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
}
function backup(){
 const key=[v('order'),v('change'),v('prefix')].join('-'), c=data.cases[key], p=v('phase'), visit=v('visit');
 const group=c.arms, main=group['check'+p], base=group.always[visit][3];
 const names=['Always','Never','Clock','Check'], ids=['always','never','clock'+p,'check'+p];
 table('a',['Rule','8','32','64','128','Δ at 128','Stream cost','Test cost'],ids.map((k,i)=>{
  const a=group[k];return [names[i],...a[visit].map(num),gap(a[visit][3]-base),pct(a.paid/65536),pct(a[visit+'_paid']/4096)];
 }));
 el('caption').textContent='Check '+(c.passed.check?'passed':'missed')+' the combined test. Across offsets its mean '+visit+' gap at 128 was '+gap(c.stats.check.gaps[visit])+'. In this offset '+main.harmful+' of '+main.enabled+' enabled stream windows cost over 0.03 more than Never.';
 let squares='<span></span>'+Array.from({length:16},(_,j)=>'<span>'+((j+1)*8)+'</span>').join('');
 data.masks[key][p].forEach((arr,i)=>{
  squares+='<b>'+(i+1)+'</b>';
  arr.forEach((on,j)=>{
   const checking=j%4===Number(p)/8;
   const style=on?(checking?'both':'on'):(checking?'probe':'off');
   squares+='<i class="'+style+'" title="Passage '+(i+1)+' · '+(j*8+1)+'–'+(j*8+8)+' · '+(on?'voting':'asleep')+(checking?' · checking':'')+'"></i>';
  });
 });
 el('grid').innerHTML=squares;
 const first=main.G_first.filter(x=>x!==null);
 el('timing').textContent='Backup voted on '+first.length+' of 32 passages and voted from the start on '+first.filter(x=>x===0).length+'.';
}
Object.keys(data.prior).forEach(k=>el('case').add(new Option(k.replace('-H',' · plain').replace('-io',' · i ↔ o').replace('-rs',' · r ↔ s'),k)));
el('case').value='SG-io';
function prior(){
 const c=data.prior[v('case')], m=c[v('mode')], f=c.fixed.carry, rules=['carry','reset','diffuse'];
 const labels=['Carry','Reset · known boundary','Diffuse'];
 table('b',['Rule','Branch','G cost','ΔH','Δstream'],rules.map((r,i)=>{
   const b=m[r]; return [labels[i],pct(b.prior[2]),gap(b.G[3]-f.G[3]),gap(b.H[3]-m.carry.H[3]),gap(b.online-m.carry.online)];
 }));
 table('curve',['Rule','8','32','64','128'],rules.map((r,i)=>[labels[i],...m[r].G.map((x,j)=>gap(x-f.G[j]))]));
 el('prior-note').textContent='Reset changed the first-return loss by '+gap(m.reset.G[3]-m.carry.G[3])+
 ' bits per character. Diffuse changed it by '+gap(m.diffuse.G[3]-m.carry.G[3])+'. The three forecasts are identical across rules for every target.';
}
document.querySelectorAll('#activation select').forEach(x=>x.onchange=backup);
document.querySelectorAll('#history select').forEach(x=>x.onchange=prior);
backup(); prior();
</script></html>"""


if __name__=='__main__':
    page(Path(sys.argv[1]))
