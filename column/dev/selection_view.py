"""C49 offline comparison of practice budgets and paired query sequences."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from cue_reliability import family


def page(folder):
    evidence = json.loads((folder/'evidence.json').read_bytes())
    reports = json.loads((folder/'summary.json').read_bytes())
    for row, report in zip(evidence, reports, strict=True):
        assert row['seed'] == report['seed']
        # Keep the exact query order. Full forecasts stay in the linked archive.
        report['items'] = [dict(raw=r['raw'], family=family(r['delta'])) for r in row['items']]
        report['runs'] = [
            {key: {policy: trace['ids'] for policy, trace in pair.items()}
             for key, pair in run.items()} for run in row['runs']]
    payload = json.dumps(reports, separators=(',', ':')).replace('<', r'\u003c')
    template = Path(__file__).with_suffix('.html.in').read_text()
    (folder/'comparison.html').write_text(template.replace('C49_DATA', payload))
    files = ('evidence.json', 'summary.json', 'comparison.html')
    (folder/'SHA256SUMS').write_text(''.join(
        f'{sha256((folder/name).read_bytes()).hexdigest()}  {name}\n' for name in files))


if __name__ == '__main__':
    page(Path(sys.argv[1]))
