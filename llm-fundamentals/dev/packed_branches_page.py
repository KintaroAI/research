"""F00059 standalone result and binary record viewer."""
import json
from pathlib import Path


def page(out):
    report = json.loads((out/'summary.json').read_text())
    payload = json.dumps(report, separators=(',', ':'), allow_nan=False)
    template = Path(__file__).with_name('packed_branches.html.in').read_text()
    assert '</' not in payload and template.count('/*DATA*/') == 1
    (out/'comparison.html').write_text(template.replace('/*DATA*/',payload))
