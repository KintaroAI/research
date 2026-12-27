"""An offline table for every archived F97 reading."""
import json

LABEL = dict(H='Plain stories', io='i ↔ o', reverse='Reversed words',
             fixed='Frozen', map='Letter map', vectors='Vectors',
             last='Final block', full='Full copy')

HEAD = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>F97 · How small can the branch be?</title>
<style>
body{max-width:68rem;margin:3rem auto;padding:0 1rem 4rem;color:#162d37;background:#f7f6f1;font:16px/1.55 system-ui}
h1,h2{font:600 clamp(1.65rem,5vw,3rem)/1.1 Georgia,serif;margin:.45em 0;letter-spacing:-.03em}
h2{font-size:1.7rem}p{max-width:75ch}nav{display:flex;flex-wrap:wrap;gap:.6rem}
a,summary{color:#065c5e;font-weight:650}nav a{padding:.25em .55em;background:#fff;border:1px solid #cee0dc;border-radius:4px}
section{background:#fff;margin:2rem 0;padding:1rem;border-top:4px solid #24766d}
div{overflow:auto}table{border-collapse:collapse;text-align:right;width:100%;font-size:.88rem;font-variant-numeric:tabular-nums}
td,th{padding:.48rem .55rem;white-space:nowrap;border-bottom:1px solid #dde3e1}th{font-weight:600}
tr>*:first-child{text-align:left;position:sticky;left:0;background:white}
thead th{color:#4d666f}tr.best>*{background:#daf0e8;color:#004339}
summary{cursor:pointer;margin:.65rem 0}small{letter-spacing:.1em;text-transform:uppercase;font-weight:bold}
</style>
<body id="top"><small>F97 · 512 updates · seed 2701</small><h1>How small can the branch be?</h1>
<p>Incoming loss measures the assigned branch before each update. Held-out loss measures the same
branch after learning. Lower scores are better. Both losses must be within 0.03 bits per character
of the full copy or better. The smallest qualifying branch is highlighted at 512.</p>
<p>Both earlier learners stay frozen. The old-probe cutoff passes by construction here.
The first return is one fresh 128-character story excerpt scored with the carried routing probabilities.
SG learned Shakespeare first. GS learned stories first. Both use the same incoming excerpts.</p>
"""


def table(head, body):
    header = ''.join('<th scope="col">'+s+'</th>' for s in head)
    return '<div><table><thead><tr>'+header+'</tr></thead><tbody>'+body+'</tbody></table></div>'


def row(values, best=False):
    return ('<tr class="best">' if best else '<tr>') + ''.join(
        f'<td>{value:.5f}</td>' if isinstance(value, float) else f'<td>{value}</td>' for value in values) + '</tr>'


def render(out):
    report = json.loads((out/'summary.json').read_text())
    links, sections = [], []
    for order, source in report['orders'].items():
        for key, case in source['conditions'].items():
            name = order+' · '+LABEL[key]
            anchor = order+'-'+key
            links.append(f'<a href="#{anchor}">{name}</a>')
            sections.append(f'<section id="{anchor}"><h2>{name}</h2>')
            best = case['decision']['smallest']
            if key == 'io':
                sections.append(f"<p>Supplied inverse swap on held-out text — {source['inverse']['H']['inverse']:.5f}</p>")
            for step in ('512', '128', '64', '32', '16'):
                body = ''
                for arm, result in case['arms'].items():
                    p = result['points'][step]
                    values = [LABEL[arm], f"{result['params']:,}", p['online'], p['probes']['H']['assigned'],
                              p['probes']['H']['routed'], p['worst']]
                    if step == '512':
                        values.append(result['first_return'])
                    body += row(values, step == '512' and arm == best)
                head = ['Branch', 'Writable', 'Incoming', 'Held out', 'Routed test', 'Worst old Δ']
                if step == '512':
                    head.append('First return')
                start = '<details open>' if step == '512' else '<details>'
                sections.append(f'{start}<summary>{step} updates</summary>'+table(head, body)+'</details>')
            changes = ''.join(row([LABEL[arm], *[value['points']['512']['old'][k]
                                                  for k in ('old-S', 'end-S', 'old-G', 'end-G')],
                                   value['rate'] or '—', f"{value['optimizer_bytes']:,}"])
                              for arm, value in case['arms'].items())
            sections.append('<details><summary>Old probe changes and costs at 512</summary>'+
                            table(['Branch', 'S original', 'S later', 'G original', 'G later', 'Rate', 'AdamW bytes'],
                                  changes)+'</details><a href="#top">Back to top</a></section>')
    text = HEAD+'<nav>'+''.join(links)+'</nav>'+''.join(sections)
    text += """<p>Learning rates were selected retrospectively on the first 128 excerpts.
    All old changes are measured against the frozen duplicate control.
    Writable counts include only private parameters. The benchmark keeps full working models in memory.</p>
    <a href="summary.json">All measurements</a> · <a href="audit.json">Independent checks</a></body></html>"""
    (out/'comparison.html').write_text(text)
