"""Offline C39 viewer. All displayed maps and outcomes come from the saved evidence."""
from hashlib import sha256
import json
from pathlib import Path
import sys


def page(folder):
    rows = json.loads((folder/'evidence.json').read_bytes())
    for row in rows:
        row['trials'] = [p for p, x in row['trials']]
        for c in row['cues'].values():
            c.pop('shuffled')
            for test in c['tests'].values():
                for k in ('gC','guC','wgC'):
                    test[k] = [[x,y.index('1')+1,z.index('1')+1] for x,y,z in test[k]]
    body = Path(__file__).with_suffix('.html.in').read_text()
    (folder/'comparison.html').write_text(body.replace('DATA_ROWS',json.dumps(rows,separators=(',',':'))))
    files = ['evidence.json','summary.json','comparison.html']
    (folder/'SHA256SUMS').write_text(''.join(
        f'{sha256((folder/name).read_bytes()).hexdigest()}  {name}\n' for name in files))


if __name__ == '__main__':
    page(Path(sys.argv[1]))
