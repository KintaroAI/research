"""Build C52's standalone comparison and checksum the scored archive."""
import hashlib
import json
from pathlib import Path
import sys

from fresh_pairs import MODES, PER_POOL, decision


def page(folder):
    pairs = json.loads((folder/'summary.json').read_bytes())
    stats = json.loads((folder/'aggregate.json').read_bytes())
    if [(r['pair'], r['seed']) for r in pairs] != [
            (i, i//PER_POOL) for i in range(2*PER_POOL)]:
        raise ValueError('Expected 32 pairs in order, 16 per pool')
    payload = dict(pairs=pairs, stats=stats,
                   decisions={mode: decision(stats[mode]) for mode in MODES})
    data = json.dumps(payload, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    template = Path(__file__).with_suffix('.html.in').read_text()
    (folder/'comparison.html').write_text(template.replace('C52_DATA', data))
    lines = []
    for name in ('evidence.json.gz', 'summary.json', 'aggregate.json', 'comparison.html'):
        with (folder/name).open('rb') as f:
            lines.append(f'{hashlib.file_digest(f, "sha256").hexdigest()}  {name}\n')
    (folder/'SHA256SUMS').write_text(''.join(lines))


if __name__ == '__main__':
    page(Path(sys.argv[1]))
