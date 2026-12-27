"""Pack the measured F00057 results into an offline comparison viewer."""
import json
from pathlib import Path


def page(out):
    report = json.loads((out/'summary.json').read_text())
    payload = json.dumps(report, separators=(',', ':'), allow_nan=False)
    assert '</' not in payload
    html = Path(__file__).with_name('branch_value.html.in').read_text()
    assert html.count('/*DATA*/') == 1
    target = out / 'comparison.html'
    body = html.replace('/*DATA*/', payload)
    if target.exists() and target.read_text() == body:
        return
    target.write_text(body)
