"""Build C45's offline comparison from the recorded results."""
from hashlib import sha256
import json
from pathlib import Path
import sys


def page(folder):
    rows = json.loads((folder / 'evidence.json').read_bytes())
    summary = json.loads((folder / 'summary.json').read_bytes())
    for row, report in zip(rows, summary, strict=True):
        assert row['seed'] == report['seed'] and row['coverage'] == report['coverage']
        row['metrics'] = {k: report[k] for k in ('cells', 'by_length', 'balanced')}
    template = Path(__file__).with_suffix('.html.in').read_text()
    payload = json.dumps(rows, separators=(',', ':')).replace('<', r'\u003c')
    (folder / 'comparison.html').write_text(template.replace('DATA_ROWS', payload))
    files = ('evidence.json', 'summary.json', 'comparison.html')
    (folder / 'SHA256SUMS').write_text(''.join(
        f'{sha256((folder / name).read_bytes()).hexdigest()}  {name}\n' for name in files))


if __name__ == '__main__':
    page(Path(sys.argv[1]))
