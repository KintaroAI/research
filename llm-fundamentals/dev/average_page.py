"""A portable comparison of two ways of saving knowledge."""
from pathlib import Path


def render(out):
    page=Path(__file__).with_suffix('.html.in').read_text()
    data=(out/'summary.json').read_text()
    (out/'comparison.html').write_text(page.replace('__DATA__',data))
