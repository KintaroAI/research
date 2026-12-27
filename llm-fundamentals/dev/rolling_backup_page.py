"""Build F98's offline comparison, decisions and first-return tables from saved traces."""
from collections import Counter
import csv
from html import escape
import json

import numpy as np

from verify_early_branch import forecast, merge

NAMES = dict(share='Share', store='Store', reference='Vote from 16',
             incoming='Incoming', exam='Exam')
POLICIES = ('incoming', 'exam')
TITLE = dict(plain='Plain stories', io='i ↔ o', repeat='Repeated z')
LIMIT = .03


def rows(path, records):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def verdict(case, name):
    hit = case['arms'][name]['trials'][0]['action'] == 'keep'
    if case['useful']:
        return 'hit' if hit else 'miss'
    return 'false alarm' if hit else 'correct rejection'


def traces(case, data):
    """Removing a slot and duplicating a sibling give different routing dynamics."""
    prior = data['reference_next']
    parent = case['arms']['reference']['parent']
    by_skill = {}
    for skill in 'GS':
        values = []
        for i,raw in enumerate(data['reference_ret_'+skill]):
            pair = raw[:,[2 if j == parent else j for j in range(2)]]
            swapped = raw.copy()
            swapped[:,parent] = swapped[:,2]
            full = forecast(raw,prior)[0]
            removed = forecast(pair,merge(prior,parent))[0]
            fixed = forecast(swapped,prior)[0]
            values.append(dict(row=i+1, all=full.mean(), removed=removed.mean(), fixed=fixed.mean(),
                               gain=(removed-full).mean(), fixed_gain=(fixed-full).mean(),
                               parent=raw[:,parent].mean(), copy=raw[:,2].mean()))
        by_skill[skill] = values
        np.testing.assert_allclose(np.mean([x['gain'] for x in values]),case['benefit'][skill],
                                   rtol=0,atol=1e-12)
    return by_skill


def chart(points):
    """Show 32 alternative first returns, ordered identically across cases."""
    bounds = [min(.0,min(points))-.01, max(.04,max(points))+.01]
    def y(x):
        return 124 - 116*(x-bounds[0])/(bounds[1]-bounds[0])
    svg = ['<svg viewBox="0 0 460 149" role="img" aria-label="Backup gains on each return">']
    for v in (.0,.03):
        svg.append(f'<line x1="47" x2="452" y1="{y(v)}" y2="{y(v)}" stroke="#869697"/>'
                   f'<text x="6" y="{y(v)+4}">{v:.2f}</text>')
    for i,v in enumerate(points):
        color = '#007260' if v>LIMIT else '#775593'
        x = 52+i*12.7
        svg.append(f'<circle cx="{x}" cy="{y(v)}" r="4.1" fill="{color}">'
                   f'<title>Return {i+1} · {v:+.5f}</title></circle>')
        if i in (0,7,15,23,31):
            svg.append(f'<text x="{x}" y="145" text-anchor="middle">{i+1}</text>')
    return ''.join(svg)+'</svg>'


def table(labels,body):
    def td(v):
        if isinstance(v,float):
            return f'<td>{v:+.5f}</td>'
        return f'<td>{escape(str(v))}</td>'
    return ('<div class="scroll"><table><thead><tr>'+''.join(f'<th>{k}</th>' for k in labels)
            +'</tr></thead><tbody>'+''.join('<tr>'+''.join(map(td,row))+'</tr>' for row in body)
            +'</tbody></table></div>')


def failures(c,name):
    item = c['arms'][name]
    reasons = [k for k,v in item['gaps'].items() if v > LIMIT]
    if c['benign'] and item['kept']:
        reasons.append('spare')
    assert (not reasons) == c['passed'][name]
    return ', '.join(reasons) or 'pass'


def sensitive(values):
    """Exploratory check of whether a single omitted passage can change a skill label."""
    gain = np.array([v['gain'] for v in values])
    return int(np.count_nonzero(((gain.sum()-gain)/(len(gain)-1) > LIMIT) != (gain.mean() > LIMIT)))


def detail(c,values):
    first = c['arms']['incoming']['trials'][0]
    total = max(c['benefit'].values())
    title = f"{TITLE[c['change']]} · {c['order']} · switch after {c['prefix']}"
    html = [f'<details><summary>{title}<span>Parent benefit {total:+.5f}</span></summary>']
    html.append(f'<p>At the first decision the learners had seen {48-c["prefix"]} new excerpts. '
                f'The first parent occupied slot {first["parent"]}. '
                f'The change {"met" if c["benign"] else "missed"} the benign criterion.</p>')
    decisions, scores, sections = [], [], []
    for name,m in c['arms'].items():
        for t in m['trials']:
            decisions.append([NAMES[name],t['at']+32,t['parent'],t['copy_gain'],t['gen_gain'],
                              t['copy_updates'],t['action']])
        def gap(field):
            return m['returns'][field]-c['arms']['store']['returns'][field]
        scores.append([NAMES[name],m['old'],m['probes']['H']-c['arms']['share']['probes']['H'],
                       m['online']-c['arms']['share']['online'],gap('G'),gap('S'),
                       m['discarded'],failures(c,name) if name in POLICIES else 'control'])
        sections.append([NAMES[name],*m['online_parts'],*m['test_parts']])
    html += ['<h3>Decisions</h3>',
             table(['Rule','After','Slot','Copy gain','Exam gain','Copy updates','Choice'],decisions),
             '<p>The exam score shown for Incoming was hidden from its decision.</p>',
             '<h3>Deployment costs</h3>',
             table(['Rule','Old','New','Online','G','S','Lost updates','Over limit'],scores),
             '<p>Old compares with the original pair before the change. New test and online '
             'compare with Share. G and S compare with Store. Lower costs are better.</p>',
             '<h3>Value of the first backup after uninterrupted learning</h3><div class="grid">']
    for skill in 'GS':
        pts = [x['gain'] for x in values[skill]]
        fixed = np.mean([x['fixed_gain'] for x in values[skill]])
        label = 'Stories' if skill == 'G' else 'Shakespeare'
        html.append(f'<div><b>{label}</b> · mean {np.mean(pts):+.5f}<br>'
                    f'Same number of slots {fixed:+.5f} · {sum(v>LIMIT for v in pts)}/32 above 0.03'
                    f'<br>Omitting one passage changes the label in {sensitive(values[skill])}/32 checks.'
                    +chart(pts)+'</div>')
    html += ['</div><p>Each point restarts at the same final probability. Positive values favor '
             'the backup. Each chart uses its own vertical scale. Hover for exact values.</p>',
             '<h3>First 32 and remaining 96 targets</h3>',
             table(['Rule','Online 1–32','Online 33–128','Test 1–32','Test 33–128'],sections),
             '</details>']
    return ''.join(html)


def page(out):
    cases = json.loads((out/'summary.json').read_text())['cases']
    assert len(cases) == 12
    returns,decisions,scores,panels,counts = [],[],[],[],{}
    for name in POLICIES:
        counts[name] = dict(Counter(verdict(c,name) for c in cases.values()),
                            passed=sum(c['passed'][name] for c in cases.values()),
                            discarded=sum(c['arms'][name]['discarded'] for c in cases.values()),
                            trials=sum(len(c['arms'][name]['trials']) for c in cases.values()))
    for key,c in sorted(cases.items(),key=lambda x:(x[1]['change'],x[1]['order'],x[1]['prefix'])):
        with np.load(out/(key+'.npz')) as data:
            values = traces(c,data)
        for skill, entries in values.items():
            returns.extend(dict(case=key,skill=skill,**v) for v in entries)
        for name in POLICIES:
            m = c['arms'][name]
            for t in m['trials']:
                decisions.append(dict(case=key,policy=name,**{k:v for k,v in t.items()
                                     if not isinstance(v,(dict,list))},
                                      **{'probe_'+k:v for k,v in t['probes'].items()}))
        scores.append([key, max(c['benefit'].values()),verdict(c,'incoming'),verdict(c,'exam'),
                       failures(c,'incoming'),failures(c,'exam')])
        counts.setdefault('omission_flips',{})[key] = {k:sensitive(values[k]) for k in 'GS'}
        panels.append(detail(c,values))
    rows(out/'returns.csv',returns)
    rows(out/'decisions.csv',decisions)
    (out/'counts.json').write_text(json.dumps(counts,indent=2)+'\n')
    html = [HEAD,'<h2>First decision and final deployment</h2>',
            '<p>A first decision is a hit if it keeps a backup worth over 0.03 on either skill. '
            'The last two columns list all missed deployment limits after 512 new excerpts. '
            'A spare counts against a rule only if sharing learned the change without damage.</p>',
            table(['Case','Value','Incoming','Exam','Incoming at 512','Exam at 512'],scores),
            '<h2>Inspect a case</h2>',*panels,'</main></html>']
    (out/'comparison.html').write_text(''.join(html))
    print(counts)


HEAD = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>F98 · When to keep a backup</title>
<style>
*{box-sizing:border-box}body{background:#f5f4ec;color:#223537;font:16px/1.5 system-ui;margin:0}
main{max-width:1040px;margin:auto;padding:clamp(12px,3.5vw,38px)}
h1,h2,h3{line-height:1.16}h1{font:clamp(32px,5vw,54px)/1.1 Georgia,serif;margin:.3em 0}
h2{margin:1.8em 0 .5em}p{max-width:76ch}strong,summary span,a{color:#00675d}
details{border-top:1px solid #99aea7;padding:.85em 0}summary{font-weight:bold;cursor:pointer}
summary span{display:inline-block;margin-left:1em;font-weight:500}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;background:#fffefa}
th,td{white-space:nowrap;font:14px/1.45 system-ui;font-variant-numeric:tabular-nums;text-align:right;
padding:.55em .85em;border-bottom:1px solid #deddd4}th{background:#26474a;color:white}
th:first-child,td:first-child{text-align:left}tr:hover{background:#d5f1eb}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:1em}
svg{display:block;background:white;width:100%;margin-top:9px;font:12px system-ui}
</style><main><strong>F98 &nbsp; / &nbsp; REUSABLE PREDICTORS</strong>
<h1>When is a backup worth keeping?</h1>
<p>Two training orders, three changes and two switch times. Compare the benefit of a moving copy on
recent text with a second requirement that the parent helps on generated text. Costs are in bits per character.</p>
<p>SG learned Shakespeare then GPT-4 stories. GS reversed the order. After 20 or 40 fresh story excerpts,
the input switches to GPT-3.5 stories. Repeat replaces the context and first 32 targets with z.</p>
<a href="decisions.csv">Decisions</a> · <a href="returns.csv">First returns</a> · <a href="summary.json">All scores</a>
"""
