"""Build the offline C47 viewer from the frozen choices and scores."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from piece_parser import PIECES


def page(folder):
    rows = json.loads((folder / 'evidence.json').read_bytes())
    reports = json.loads((folder / 'summary.json').read_bytes())
    for row, report in zip(rows, reports, strict=True):
        assert row['seed'] == report['seed']
        row['scores'] = report['scores']
        row['census'] = report['census']
        row['records'] = [x for x in row['records'] if len(x['raw']) == 15]
    payload = json.dumps([PIECES, rows], separators=(',', ':')).replace('<', r'\u003c')
    template = Path(__file__).with_suffix('.html.in').read_text()
    (folder / 'comparison.html').write_text(template.replace('C47_DATA', payload))
    files = ('evidence.json', 'summary.json', 'comparison.html')
    (folder / 'SHA256SUMS').write_text(''.join(
        f'{sha256((folder / name).read_bytes()).hexdigest()}  {name}\n' for name in files))


if __name__ == '__main__':
    page(Path(sys.argv[1]))
