"""Render F00073 as a standalone, offline web page."""
import json
from pathlib import Path


def render(out):
    report = json.loads((out/'summary.json').read_text())
    assert not report['decision']['adaptive'] and report['decision']['short']
    assert all(r['best']=='Fast' for info in report['cases'].values() for r in info['stretches'])
    data = json.dumps(report,separators=(',',':'),allow_nan=False)
    assert '</' not in data
    template = Path(__file__).with_suffix('.html.in').read_text()
    assert template.count('/*DATA*/')==1
    (out/'comparison.html').write_text(template.replace('/*DATA*/',data))
