"""Offline scorecard for F00031 and its rate comparison."""
import json
from pathlib import Path


def render(out, base=None):
    d = json.loads((out/'summary.json').read_text())
    v = json.loads((base/'summary.json').read_text()) if base else None
    page = Path(__file__).with_suffix('.html.in').read_text()
    page = page.replace('__DATA__',json.dumps(d)).replace('__BASE__',json.dumps(v))
    page = page.replace('__NUMBER__','F00032' if v else 'F00031')
    (out/'comparison.html').write_text(page)
