"""F116 portable loss, release and performance comparison."""
from pathlib import Path
import json
import sys


def render(out):
    template = Path(__file__).with_suffix('.html.in').read_text()
    for name,mark in [('summary','REPORT_HERE'),('stream','TIME_HERE')]:
        data = json.loads((out/(name+'.json')).read_text())
        payload = json.dumps(data,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
        assert template.count(mark)==1
        template = template.replace(mark,payload)
    path = out/'comparison.html'
    path.write_text(template)
    print('F116 offline comparison',path.stat().st_size,'bytes')


if __name__=='__main__':
    render(Path(sys.argv[1]))
