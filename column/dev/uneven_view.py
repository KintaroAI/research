"""Use the matched C36 viewer and show C37's actual coverage and failed cue."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import discover_groups_view as base


def run(folder):
    base.render(folder)
    html = folder/'comparison.html'
    text = html.read_text()
    summary = json.loads((folder/'summary.json').read_text())
    cov = {s['seed']: s['coverage'] for s in summary}
    changes = [
        ('C36', 'C37'),
        ('Finding an operation inside six actions', 'Discovering groups through random exploration'),
        ('Each six-action sequence is tried 20 times with different placements.',
         'Paths and positions are sampled independently with replacement.'),
        ('Both frozen models saw the same 64 action strings at all possible placements. This balanced schedule favors exact recovery.',
         'Both seeds saw all 64 paths by trial 640. They covered 2,269 of 2,304 possible path and placement combinations at the end.'),
        ('<section><h2>2 · Which sequence wins?</h2>',
         '<section><h2>2 · Which sequence wins?</h2><p id="cov"></p>'),
        ('function render(){', 'const coverage='+json.dumps(cov)+';\nfunction render(){'),
        ('const path=r.trials[t][0]', """const q=$('cue').value;
 $('cov').textContent='Distinct paths / placements for this cue at each checkpoint'+
 Object.entries(coverage[r.seed]).map(([n,o])=>' · '+n+' trials → '+o.paths+' / '+o.cells[q]).join('')+
 '. There are 64 paths and '+64*(7-m)+' possible path and position combinations.';
 const path=r.trials[t][0]"""),
        ('render();$(\'alias\').click();', """$('seed').value='1';$('cue').value='w';
 $('method').value='Separate';render();$('alias').click();""")]
    for old, new in changes:
        if old not in text:
            raise ValueError(old)
        text = text.replace(old, new)
    html.write_text(text)
    names = ('evidence.json', 'summary.json', 'comparison.html')
    (folder/'SHA256SUMS').write_text(''.join(
        f'{sha256((folder/name).read_bytes()).hexdigest()}  {name}\n' for name in names))


if __name__ == '__main__':
    run(Path(sys.argv[1]))
