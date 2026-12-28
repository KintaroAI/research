"""Build C51's offline comparison from its scored archives."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from cue_reliability import family


def schedules(group):
    # AB learns from A on B's schedule. BA does the reverse.
    if any(group[x+y]['ids'] != group[y+y]['ids'] for x, y in ('AB', 'BA')):
        raise ValueError('Borrowed queries differ from the donor schedule')
    return {s: {k: group[s+s][k] for k in ('ids', 'scores')} for s in 'AB'}


def page(folder):
    evidence = json.loads((folder/'evidence.json').read_bytes())
    reports = json.loads((folder/'summary.json').read_bytes())
    for row, report in zip(evidence, reports, strict=True):
        if row['seed'] != report['seed']:
            raise ValueError('Evidence and summary seeds differ')
        report['items'] = [dict(raw=r['raw'], family=family(r['delta'])) for r in row['items']]
        report['runs'] = [{key: schedules(group) for key, group in run.items()}
                          for run in row['runs']]
    payload = json.dumps(reports, separators=(',', ':')).replace('<', r'\u003c')
    template = Path(__file__).with_suffix('.html.in').read_text()
    (folder/'comparison.html').write_text(template.replace('C51_DATA', payload))
    files = ('evidence.json', 'summary.json', 'comparison.html')
    (folder/'SHA256SUMS').write_text(''.join(
        f'{sha256((folder/name).read_bytes()).hexdigest()}  {name}\n' for name in files))


if __name__ == '__main__':
    page(Path(sys.argv[1]))
