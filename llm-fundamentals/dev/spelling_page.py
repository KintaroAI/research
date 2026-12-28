"""F117. Package the archived scores in a self-contained comparison."""
import json
from pathlib import Path
import sys


def render(out):
    report = json.loads((out/'summary.json').read_bytes())
    # Keep raw text inside the JSON script tag, even if a future label contains markup.
    payload = json.dumps(report,sort_keys=True,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    template = Path(__file__).with_suffix('.html.in').read_text()
    assert template.count('F117_JSON')==1
    path = out/'comparison.html'
    path.write_text(template.replace('F117_JSON',payload),encoding='utf-8')
    print('F117 offline comparison',path.stat().st_size,'bytes')


if __name__=='__main__':
    render(Path(sys.argv[1]))
