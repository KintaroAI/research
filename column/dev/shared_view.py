"""Build C53's offline viewer and checksum the four archive files."""
import hashlib
import json
from pathlib import Path
import sys


def page(folder):
    pairs = json.loads((folder/'summary.json').read_bytes())
    stats = json.loads((folder/'aggregate.json').read_bytes())
    if [(r['pair'], r['seed']) for r in pairs] != [(i, i//16) for i in range(32)]:
        raise ValueError('Expected 32 ordered pairs, 16 per pool')
    for pair in pairs:
        for mode in ('Full', 'Held'):
            for arm in ('Independent', 'Shared', 'Hybrid'):
                for learner in ('A', 'B'):
                    pair[mode][arm][learner].pop('by_family', None)
    data = json.dumps(dict(pairs=pairs, stats=stats), separators=(',', ':'), allow_nan=False)
    template = Path(__file__).with_suffix('.html.in').read_text()
    (folder/'comparison.html').write_text(template.replace('C53_DATA', data.replace('<', r'\u003c')))
    lines = []
    for name in ('evidence.json.gz', 'summary.json', 'aggregate.json', 'comparison.html'):
        with (folder/name).open('rb') as f:
            lines.append(f'{hashlib.file_digest(f, "sha256").hexdigest()}  {name}\n')
    (folder/'SHA256SUMS').write_text(''.join(lines))


if __name__ == '__main__':
    page(Path(sys.argv[1]))
