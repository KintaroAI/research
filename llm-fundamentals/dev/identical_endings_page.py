"""F00070 offline comparison and probability mixer."""
import json
from pathlib import Path


def render(out):
    data = json.loads((out/'summary.json').read_text())
    template = Path(__file__).with_suffix('.html.in').read_text()
    payload = json.dumps(data,separators=(',',':'),allow_nan=False)
    assert '</' not in payload and template.count('/*DATA*/')==1
    (out/'comparison.html').write_text(template.replace('/*DATA*/',payload))
