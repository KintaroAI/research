"""Compare both source orders and the two routing partitions."""
import json
from pathlib import Path


def render(out):
    page=Path(__file__).with_suffix('.html.in').read_text()
    (out/'comparison.html').write_text(page.replace('__DATA__',(out/'summary.json').read_text()))
