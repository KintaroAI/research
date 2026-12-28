"""F138. Offline, native disclosures for the twelve decisions."""
import json
from pathlib import Path
import sys

HEAD = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>F138 · How long do we need two readers?</title>
<style>
*{box-sizing:border-box}body{background:#f5f3ea;color:#152e39;margin:0;font:16px/1.5 system-ui,sans-serif}
main{max-width:55rem;margin:auto;padding:clamp(12px,3vw,36px)}
h1{font:normal clamp(2.2rem,5vw,3.6rem)/1.08 Georgia,serif;margin:.4em 0}
header{font:600 .85rem monospace;letter-spacing:.1em;color:#166052}
details{background:white;margin:.7em 0;border-radius:7px;padding:.8em}
summary{cursor:pointer;font-weight:640;color:#164a48}
summary:focus-visible,.scroll:focus-visible{outline:3px solid #ac440a;outline-offset:3px}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:.88rem;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid #d6dfdf;white-space:nowrap;padding:.6em .4em;text-align:right}
th:first-child{text-align:left}tbody tr:nth-last-child(-n+2){background:#deeeeb}
caption{font-weight:600;text-align:left;margin:.5em 0}
small{color:#305855}footer{margin-top:1.6em;border-top:1px solid #59847d}
</style></head><body><main><header>F138 &nbsp; / &nbsp; FROZEN INFERENCE</header>
<h1>How long do we need two readers?</h1>
<p>One reader tests the first 32 characters. Rouse invites its partner only when that
prefix costs more than usual. Once both have read it, Prefix keeps its winner immediately.
Agree waits until the same winner leads by eight bits on the continuation.</p>
<p>Require at most 0.03 extra bits per character over Always on each style,
and at least 35% fewer forecasts per balanced trial. Lower loss is better.</p>"""


def table(title, labels, data):
    cells = ''.join(f'<th scope="col">{k}</th>' for k in labels)
    body = []
    for name, *values in data:
        row = ''.join(f'<td>{x}</td>' for x in values)
        body.append(f'<tr><th scope="row">{name}</th>{row}</tr>')
    return (f'<div class="scroll" tabindex="0"><table><caption>{title}</caption>'
            f'<thead><tr>{cells}</tr></thead><tbody>{"".join(body)}</tbody></table></div>')


def render(data):
    cases = data['cases']
    overall = []
    for name, count in data['passes'].items():
        values = [case['rules'][name] for case in cases.values()]
        worst = max(r[s]['gap'] for r in values for s in ('story','play'))
        least = min(r['saved'] for r in values)
        overall.append((name, f'{worst:+.5f}', f'{least:.2%}', f'{count}/12'))
    parts = [HEAD, table('All trials', ['Rule','Worst excess','Least saved','Passes'], overall),
             '<h2>Inspect a trial</h2><p>Each trial uses 506 stories and 506 Shakespeare passages. '
             'Each starts from one of two pretrained models. Open a row for losses and forecast counts.</p>']
    for key, case in cases.items():
        rules = case['rules']
        a, p = (rules['Rouse + '+k] for k in ('Agree','Prefix'))
        parts.append(f'<details{" open" if key == "00" else ""}><summary>Trial {key} · '
                     f'Rouse + Agree saved {a["saved"]:.2%} · Rouse + Prefix saved {p["saved"]:.2%}</summary>')
        parts.append(f'<p>Reader {case["busy"]+1} starts. Its threshold is {case["threshold"]:.5f} '
                     f'bits per character. It invited the other reader on {case["story_calls"]} stories '
                     f'and {case["play_calls"]} Shakespeare passages.</p>')
        rows = []
        for name, v in rules.items():
            rows.append((name, f'{v["story"]["bpc"]:.5f}', f'{v["story"]["gap"]:+.5f}',
                         f'{v["play"]["bpc"]:.5f}', f'{v["play"]["gap"]:+.5f}',
                         f'{v["cost"]:,}', f'{v["saved"]:.2%}', 'Yes' if v['passed'] else 'No'))
        parts.append(table('Loss and cost', ['Rule','Story','Extra','Play','Extra','Forecasts','Saved','Pass'], rows))
        parts.append('<p>Extra is relative to Always. Rouse alone gives the cost of skipped invitations. '
                     'The following changes measure the added effect of releasing a reader on invited passages, '
                     'averaged over all 506 of each style.</p>')
        parts.append(table('Extra loss over Rouse', ['Rule','Story','Play'],
                           [(name, f'{rules[name]["story"]["release"]:+.5f}',
                             f'{rules[name]["play"]["release"]:+.5f}')
                            for name in ('Rouse + Agree','Rouse + Prefix')]))
        parts.append('</details>')
    parts.append("""<footer><p>Always mixes two forecasts, starting with equal shares on each 96-target
suffix and updating after each observation. Rouse uses the same mix if it invites the other reader.
The threshold uses the mean plus one sample standard deviation of the busier reader's
last 1,024 training prefix losses.</p><small>Every active prefix costs 32 forecasts per reader.
Costs assume cached state. This replay measures neither latency nor storage savings.
The open passages are shared across trials.</small></footer></main></body></html>""")
    return '\n'.join(parts)


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    report = json.loads((folder/'summary.json').read_text())
    with (folder/'comparison.html').open('x') as output:
        output.write(render(report))
