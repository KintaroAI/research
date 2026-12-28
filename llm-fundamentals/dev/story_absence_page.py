"""Package F109's checked summary as a self-contained comparison."""
import json
from pathlib import Path
import sys


def page(out):
    report = json.loads((out/'summary.json').read_text())
    template = Path(__file__).with_name('story_absence_page.html.in').read_text()
    data = json.dumps(report, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
    html = template.replace('/*SCORES*/', data)
    (out/'comparison.html').write_text(html)


if __name__ == '__main__':
    page(Path(sys.argv[1]))
