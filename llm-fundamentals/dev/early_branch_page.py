"""F96. Standalone, offline inspection of each decision and actual return."""
from html import escape
import json
import numpy as np


HEAD = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>F96 · A second chance to keep a skill</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:68rem;background:#f7f6f1;color:#142e38;
font:16px/1.55 system-ui;padding:2rem 1rem 5rem}h1,h2{line-height:1.15;letter-spacing:-.035em}
h1{font-size:clamp(2rem,6vw,3.4rem);max-width:18em;margin:.4em 0}
h2{margin-top:2rem}p{max-width:54em}small,th{font-weight:650;font-size:.84rem}
a{color:#115d77}table{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:.45em .65em;border-bottom:1px solid #dadfdf}th:first-child,td:first-child{text-align:left}
div{overflow:auto}summary{cursor:pointer;font-weight:650;padding:.7rem 0}details{background:white;margin:.6em 0;
border-radius:.6rem;padding:.25rem 1rem .6rem;border:1px solid #e2e3dc}mark{display:inline-block;
padding:0 .65em;border-radius:1em;font-size:.88rem;background:#eee}mark.keep{background:#b9efda;color:#004835}
mark.replace{background:#ffdfc2;color:#703711}td.high{font-weight:bold;color:#a13e15}
svg{display:block;width:100%;background:#edf0f1}blockquote{border-left:3px solid #41928a;padding:.3em 1em;
margin:1em 0;font-family:monospace;overflow-wrap:anywhere}footer{margin:2em 0}nav a{margin-right:.8em}
</style>
<small>F96 &nbsp; / &nbsp; 27 DEC 2026 &nbsp; / &nbsp; LANGUAGE</small>
<h1>When should a temporary branch survive?</h1>
<p>The network keeps a frozen parent while its copy learns. Both forecast alongside the other original
learner. Each trial has four chances to measure the value of both siblings. Only the decision at
<strong>128 updates after the fork</strong> affects the remaining training.</p>
<p><mark class="keep">Keep both</mark> means each helped by more than 0.03 bits per character.
<mark class="replace">Replace parent</mark> means only the copy cleared its threshold.
<mark>Release copy</mark> means it failed its threshold. The parent can then resume learning.</p>
<p>SG learned Shakespeare first, GS learned stories first. Each row uses the same 512 incoming excerpts
within a condition. The familiar Shakespeare control starts 1,024 updates earlier. A lower loss is better.</p>"""

NAMES = {'io':'Swap i ↔ o', 'ae':'Swap a ↔ e', 'H':'Plain stories', 'S':'Familiar Shakespeare'}
METHODS = {'p0':'Scheduled · phase 0', 'p64':'Scheduled · phase 64', 'alarm':'Surprise alarm'}


def table(labels, rows):
    header = ''.join(f'<th>{v}</th>' for v in labels)
    cells = ''.join('<tr>'+''.join(f'<td>{v}</td>' for v in row)+'</tr>' for row in rows)
    return f'<div><table><thead><tr>{header}</tr></thead><tbody>{cells}</tbody></table></div>'


def change(case, probes):
    old = max(v-case['initial'][k] for k,v in probes.items() if k!='H')
    return f'<strong>{old:+.4f}</strong>' if old>.03 else f'{old:+.4f}'


def badge(label):
    text = dict(keep='Keep both', replace='Replace parent', release='Release copy')
    return f'<mark class="{label}">{text[label]}</mark>'


def timeline(data, parent):
    prior = data['return_prior_all']
    paths = []
    for j, color in [(2,'#bd6820'),(parent,'#007266'),(1-parent,'#606396')]:
        points = ' '.join(f'{i*6},{120-weight*116:.3f}' for i,weight in enumerate(prior[:,j]))
        paths.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{points}"/>')
    return ('<p>Before each of 128 return characters, the <b style="color:#007266">parent</b>, '
            '<b style="color:#bd6820">copy</b> and <b style="color:#606396">other learner</b> '
            'share the vote. The vertical scale runs from zero to one. The trial keeps both siblings '
            'for this diagnostic.</p><svg role="img" aria-label="Probabilities before each returning character" '
            'viewBox="0 0 762 124">'+''.join(paths)+'</svg>')


def page(out):
    report = json.loads((out/'summary.json').read_text())
    names = [order+'-'+key for order in report['orders'] for key in NAMES]
    html = [HEAD, '<nav>'+''.join(f'<a href="#{i}">{i}</a>' for i in names)+'</nav>',
            '<p>Old cost is the largest increase on four earlier open tests. New gap compares with '
            'continued sharing on the new test. Return is the first fresh story excerpt after training. '
            'All scores use bits per character. Expand a trial to inspect the evidence.</p>']
    for order, cases in report['orders'].items():
        for key, title in NAMES.items():
            case = cases[key]
            label = order+'-'+key
            arms = case['forks']
            html.append(f'<h2 id="{label}">{order} · {title}</h2>')
            def row(name, scores, ret):
                probes = scores['probes']
                gap = probes.get('H',0)-case['shared']['probes'].get('H',0)
                return [name, change(case, probes), f'{gap:+.4f}' if key!='S' else '—',
                        f"{scores['online']:.4f}", f'{ret:.4f}']
            rows = [row('Share', case['shared'], case['shared']['return'])]
            if 'alarm' in arms:
                a = arms['alarm']['final']
                rows.append(row('Permanent at alarm', a, a['return']['all']))
            else:
                html.append('<p>No alarm. Both alarm policies continued sharing.</p>')
            for method, arm in arms.items():
                scores = arm['deployed']
                rows.append(row(METHODS[method], scores, scores['return']))
            html.append(table(('Deployed policy','Old cost','New gap','Online','Return'), rows))
            for method, arm in arms.items():
                html.append(f"""<details><summary>{METHODS[method]} · after {arm['at']} excerpts
                    &nbsp; {badge(arm['points']['128']['action'])}</summary>""")
                html.append('<p>Each number measures the loss from removing one learner. Test the parent on its '
                            'pre-fork generated passages and take the larger value across both generators. '
                            'Test the copy on the last 16 incoming excerpts. Fixed keeps three slots and '
                            'uses the surviving sibling twice. Strict raises the parent threshold to 0.15.</p>')
                rows = []
                for tick, pt in arm['points'].items():
                    p = max(g['without_parent']-g['all'] for g in pt['generated'])
                    c = pt['incoming']['without_copy']-pt['incoming']['all']
                    rows.append([tick, f'{p:+.4f}', f'{c:+.4f}', badge(pt['action']),
                                 badge(pt['fixed']), badge(pt['strict'])])
                html.append(table(('Updates','Parent','Copy','Choice','Fixed','Strict'), rows))
                ret = arm['final']['return']
                html.append(table(('Return check','Loss'),[(name, f'{ret[x]:.5f}') for name,x in [
                    ('Parent alone','parent'),('Copy alone','copy'), ('All three','all'),
                    ('Remove parent','without_parent'),('Remove copy','without_copy'),
                    ('Replace parent with copy','replace_parent')]]))
                with np.load(out/f'{label}-{method}.npz') as data:
                    html.append(timeline(data, arm['parent']))
                    text = escape(data['samples'][arm['parent'],0].tobytes().decode('ascii'))
                    html.append(f'<p>First passage generated by the parent for evaluation</p><blockquote>{text}</blockquote>')
                html.append('</details>')
    html.append('<footer>One seed · Same return text across conditions · <a href="summary.json">Full scores</a></footer></html>')
    (out/'comparison.html').write_text('\n'.join(html))
