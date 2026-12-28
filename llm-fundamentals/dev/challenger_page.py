"""F110. Assemble a standalone viewer with no network dependencies."""
from pathlib import Path
import json
import sys


def page(out):
    data = json.loads((out/'summary.json').read_text())
    payload = json.dumps(data,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    template = Path(__file__).with_name('one_challenger.html.in').read_text()
    (out/'comparison.html').write_text(template.replace('/*DATA*/',payload))


if __name__ == '__main__':
    page(Path(sys.argv[1]))
