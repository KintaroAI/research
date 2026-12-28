"""Build the C44 offline comparison using only the recorded choices and probes."""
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
        row['metrics'] = {k: report[k] for k in ('segmentation', 'progression', 'transfer', 'strata')}
        for arm in ('Infer', 'Blind', 'Known'):
            row['parses'][arm] = {k: row['parses'][arm][k] for k in ('weights', 'ties', 'count_ties', 'posterior')}
        for cue in row['cues'].values():
            cue['tests'] = {k: cue['tests'][k] for k in ('Infer', 'Blind', 'Known')}
            for test in cue['tests'].values():
                for context in ('gC', 'guC', 'wgC'):
                    test[context] = [[grid, button.index('1') + 1, donor.index('1') + 1]
                                     for grid, button, donor in test[context]]

    template = Path(__file__).with_suffix('.html.in').read_text()
    (folder / 'comparison.html').write_text(
        template.replace('DATA_ROWS', json.dumps(rows, separators=(',', ':'))))
    files = ('evidence.json', 'summary.json', 'comparison.html')
    (folder / 'SHA256SUMS').write_text(''.join(
        f'{sha256((folder / name).read_bytes()).hexdigest()}  {name}\n' for name in files))


if __name__ == '__main__':
    page(Path(sys.argv[1]))
