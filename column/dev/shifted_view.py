"""Build the standalone C41 comparison from its two local result files."""
from hashlib import sha256
import json
from pathlib import Path
import sys


def page(folder):
    rows = json.loads((folder / 'evidence.json').read_bytes())
    summary = json.loads((folder / 'summary.json').read_bytes())
    for row, report in zip(rows, summary, strict=True):
        assert row['seed'] == report['seed']
        row['trials'] = [p for p, _ in row['trials']]
        row['metrics'] = {key: report[key] for key in ('transfer', 'half', 'alignment', 'shift_alignment', 'diagnostics')}
        for cue in row['cues'].values():
            for arm in cue['tests'].values():
                for context in ('gC', 'guC', 'wgC'):
                    arm[context] = [[grid, response.index('1') + 1, swapped.index('1') + 1]
                                    for grid, response, swapped in arm[context]]

    template = Path(__file__).with_suffix('.html.in').read_text()
    body = template.replace('DATA_ROWS', json.dumps(rows, separators=(',', ':')))
    (folder / 'comparison.html').write_text(body)
    files = ('evidence.json', 'summary.json', 'comparison.html')
    (folder / 'SHA256SUMS').write_text(''.join(
        f'{sha256((folder / name).read_bytes()).hexdigest()}  {name}\n' for name in files))


if __name__ == '__main__':
    page(Path(sys.argv[1]))
