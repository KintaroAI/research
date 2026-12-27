"""Offline playback of the 40 stored blocks, without learner code."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from verify_discover_groups import effect


def render(out):
    rows = json.loads((out/'evidence.json').read_text())
    summary = json.loads((out/'summary.json').read_text())
    for row, stats in zip(rows, summary, strict=True):
        for cue, methods in row.items():
            target = stats['cues'][cue]['target']
            for name, series in methods.items():
                del series['tests']
                series['target'] = target
                series['evicted'] = stats['cues'][cue]['rules'][name]['evicted']
                series['admitted'] = stats['cues'][cue]['rules'][name]['admitted']
                for block in series['blocks']:
                    for slot in block['slots']:
                        word = slot[0]
                        slot[-1] = round(slot[-1],5)
                        slot.append(2 if effect(word)==effect(target) and len(word)==len(target)
                                    else int(effect(word)==effect(target)))
    template = Path(__file__).with_suffix('.html.in').read_text()
    (out/'comparison.html').write_text(template.replace('HISTORIES',json.dumps(rows,separators=(',',':'))))
    hashes = [sha256((out/name).read_bytes()).hexdigest()+'  '+name
              for name in ('evidence.json','summary.json','comparison.html')]
    (out/'SHA256SUMS').write_text('\n'.join(hashes)+'\n')


if __name__ == '__main__':
    render(Path(sys.argv[1]))
