"""F136. Self-contained offline comparison. All controls work without scripts."""
import json
from pathlib import Path
import sys

import numpy as np


def table(body, headings):
    labels = ''.join(f'<th scope="col">{key}</th>' for key in headings)
    return (f'<div class="scroll" tabindex="0"><table><thead><tr>{labels}</tr></thead>'
            f'<tbody>{body}</tbody></table></div>')


def group(seed, name, rules, traces):
    title = dict(story='Stories', play='Shakespeare', rare='One in 32')[name]
    rare = name == 'rare'
    rows = []
    for rule, r in rules.items():
        if rare:
            score = (31*r['story']['bpc'] + r['play']['bpc'])/32
            gap, saving = r['rare_gap'], r['rare_saved']
        else:
            score, gap, saving = (r[name][key] for key in ('bpc', 'gap', 'saved'))
        work = 256*(1-saving)
        rows.append(f'<tr><th scope="row">{rule}</th><td>{score:.5f}</td>'
                    f'<td>{gap:+.5f}</td><td>{work:.2f}</td><td>{100*saving:.2f}%</td></tr>')
    panel = f'<section id="s{seed}{name}"><h2>{title} · {seed}</h2>'
    if rare:
        panel += ('<p>Expected loss and forecasts for 31 stories to one Shakespeare passage. '
                  'This is a reweighting of the same probes. Check each style separately for the loss gate.</p>')
    else:
        panel += '<p>506 passages. The loss allowance is +0.03 on each style separately.</p>'
    panel += table(''.join(rows), ['Rule', 'Bits/char', 'vs Always', 'Forecasts', 'Saved'])
    if rare:
        return panel + '</section>'
    decisions = []
    for rule in ('Agree', 'Prefix', 'Clock', 'Never'):
        d = rules[rule][name]
        decisions.append(f'<tr><th scope="row">{rule}</th><td>{d["dual"]:.2f}</td>'
                         f'<td>{d["first"]}</td><td>{d["second"]}</td>'
                         f'<td>{d["both"]}</td><td>{d["wrong"]}</td></tr>')
    panel += '<h3>Who finishes the passage?</h3>'
    panel += table(''.join(decisions), ['Rule', 'Dual', 'First', 'Second', 'Both', 'Lost'])
    panel += ('<p>Dual is the average number of suffix targets seen by both readers. '
              'Lost counts passages where the unused reader would have predicted the '
              'remaining targets better. That comparison is available only afterwards.</p>')
    d = rules['Agree'][name]
    i = d['worst']-1 + (506 if name == 'play' else 0)
    a = traces[1, i]
    end = ['the first reader', 'the second reader', 'both readers'][int(a['kept'])]
    panel += (f'<details><summary>Largest extra loss from Agree</summary><p>Passage {d["worst"]}. '
              f'After {a["dual"]} shared suffix targets, {end} finished. '
              f'Agree scored {a["bpc"]:.5f}, compared with {traces[0, i]["bpc"]:.5f} '
              f'for Always. Across all 506 passages, losing decisions contributed '
              f'{d["wrong_gap"]:+.5f} bits per character to the average gap.</p></details>')
    return panel + '</section>'


def page(data, traces):
    switches, panels, panels_css, verdicts = [], [], [], []
    for idx, (seed, case) in enumerate(data['cases'].items()):
        rules = case['rules']
        a = rules['Agree']
        verdict = 'passed' if a['passed'] else 'missed'
        match = 'within' if case['matched'] else 'outside'
        verdicts.append(f'<p><b>Seed {seed}</b> · Agree {verdict} the combined test, '
                        f'saving {100*a["saved"]:.2f}% across both probes. Clock differed by '
                        f'{case["clock_distance"]:.2f} dual targets, {match} the two-target tolerance.</p>')
        for name, title in (('story', 'Stories'), ('play', 'Shakespeare'), ('rare', 'One in 32')):
            code = seed + name
            checked = ' checked' if not switches else ''
            switches.append(f'<input id="r{code}" type="radio" name="probe"{checked}>'
                            f'<label for="r{code}">{seed} · {title}</label>')
            panels_css.append(f'#r{code}:checked ~ #s{code}')
            panels.append(group(seed, name, rules, traces[idx]))
    template = Path(__file__).with_suffix('.html.in').read_text()
    return (template.replace('@CSS@', ','.join(panels_css)).replace('@VERDICTS@', ''.join(verdicts))
            .replace('@CONTROLS@', ''.join(switches)).replace('@PANELS@', ''.join(panels)))


def main(root):
    html = page(json.loads((root/'summary.json').read_text()), np.load(root/'rows.npy'))
    with (root/'comparison.html').open('x') as target:
        target.write(html)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
