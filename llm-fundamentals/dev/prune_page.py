"""Offline viewer of the recorded F00056 comparisons."""
import json
from pathlib import Path


def page(out):
    data = json.loads((out/'summary.json').read_text())
    payload = json.dumps(data, separators=(',', ':'), allow_nan=False)
    assert '</' not in payload
    template = Path(__file__).with_name('prune.html.in').read_text()
    assert template.count('/*DATA*/') == 1
    (out/'comparison.html').write_text(template.replace('/*DATA*/', payload))
