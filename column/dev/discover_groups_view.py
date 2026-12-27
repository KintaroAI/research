"""Offline view of C36. Render only stored trials and audited answers."""
from hashlib import sha256
import json
from pathlib import Path
import sys


def render(out):
    compact = []
    for row in json.loads((out/'evidence.json').read_text()):
        # The audit archive keeps every intermediate. Only the selected groups
        # and the comparator answers need to travel with this page.
        for cue in row['cues'].values():
            for trial in cue['tests'].values():
                for key in ('gC', 'BgC', 'gAC'):
                    trial[key] = [[x, a.index('1'), b.index('1')] for x, a, b in trial[key]]
        compact.append(row)
    js = json.dumps(compact, separators=(',', ':'))
    template = Path(__file__).with_suffix('.html.in').read_text()
    (out/'comparison.html').write_text(template.replace('DATA_ROWS', js))
    hashes = [sha256((out/name).read_bytes()).hexdigest()+'  '+name
              for name in ('evidence.json', 'summary.json', 'comparison.html')]
    (out/'SHA256SUMS').write_text('\n'.join(hashes)+'\n')


if __name__ == '__main__':
    render(Path(sys.argv[1]))
