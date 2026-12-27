"""Compact offline comparison of private paths."""
import json
from pathlib import Path


def render(out):
    data = json.loads((out/'summary.json').read_text())
    for arm in data['arms']:
        for record in arm['records']:
            for corpus in 'AB':
                record[corpus] = record[corpus]['bpb']
    page = Path(__file__).with_name('private_page.html.in').read_text()
    (out/'comparison.html').write_text(page.replace('__DATA__', json.dumps(data)))
