"""Local progress report for F165–F169. Never read training data or modify a fit."""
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


def landing(out, roots, final):
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%d %b %Y · %H:%M UTC')
    cards = []
    links = []
    for run, (name, title, caption) in RUNS.items():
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
        cards.append(f'<section><h2><small>F{run}</small> {section}</h2><p>{caption}</p>{body}</section>')
    summary = 'Final comparisons' if final else 'In progress · Reload for the latest results'
    text = PAGE.replace('STAMP', stamp).replace('STATE', summary).replace('SECTIONS', ''.join(cards))
    out.parent.mkdir(exist_ok=True, parents=True)
    tmp = out.with_suffix('.partial')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(out)
    if final:
        assert len(links) == len(RUNS)
        with ZipFile(out.parent.with_suffix('.zip'), 'w', compression=ZIP_DEFLATED) as archive:
            archive.write(out, out.parent.name+'/index.html')
            for source, name in links:
                archive.write(source, name)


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
             for i, description in RUNS.items()}
    landing(args.out or args.store.parent/'2026-12-29-channels/index.html', roots, args.final)
