"""Bundle F112 results in a portable, offline comparison."""
from pathlib import Path
import json
import sys


def render(out):
    report = json.loads((out/'summary.json').read_bytes())
    report['orders'] = {}
    for order in ('SG','GS'):
        info = json.loads((out/(order+'.json')).read_bytes())
        report['orders'][order] = {key:info[key] for key in ('counts','chosen')}
    template = Path(__file__).with_suffix('.html.in').read_text()
    data = json.dumps(report,separators=(',',':'),allow_nan=False)
    assert template.count('REPORT_HERE')==1 and '<' not in data
    (out/'comparison.html').write_text(template.replace('REPORT_HERE',data))
    print('F112 offline comparison',(out/'comparison.html').stat().st_size,'bytes')


if __name__=='__main__':
    render(Path(sys.argv[1]))
