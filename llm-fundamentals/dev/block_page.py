"""Offline timeline for long sequential training, paired with F00033."""
from pathlib import Path
import json


def render(out):
    report = json.loads((out/'summary.json').read_text())
    template = Path(__file__).with_suffix('.html.in').read_text()
    (out/'comparison.html').write_text(template.replace('__DATA__',json.dumps(report['arms'])))
