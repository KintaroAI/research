"""F00030. Compare equal training budgets at every attempted doubling."""
from pathlib import Path
import json


def render(out):
    results = json.loads((out/'summary.json').read_text())
    points = [{'step':2048, 'arms':results['initial']}, *results['points']]
    table = []
    for point in points:
        row = {'step':point['step'], 'arms':[]}
        for arm in point['arms']:
            snap = arm['records'][-1]
            row['arms'].append(dict(name=arm['name'], private=arm['private'],
                A=snap['A']['bpb'], B=snap['B']['bpb'],
                mixed={k:r['scores'] for k,r in arm['mixed'].items() if k[0]!='0'}))
        table.append(row)
    template = Path(__file__).with_suffix('.html.in').read_text()
    (out/'comparison.html').write_text(template.replace('__DATA__',json.dumps(table)))
