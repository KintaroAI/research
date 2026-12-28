"""F118. Build one self-contained browser comparison from the audited summary."""
import json
from pathlib import Path
import sys


def build(directory):
    record = json.loads((directory/'summary.json').read_bytes())
    assert len(record['cases']) == 196
    for case in record['cases'].values():
        focus = case['focus']
        if focus is None:
            continue
        for k in ('prior_bpc', 'changed_bpc'):
            focus[k] = round(focus[k], 8)
        margin = [round(x, 8) for x in focus['excess']]
        assert [x > 0 for x in margin] == [x > 0 for x in focus['excess']]
        focus['excess'] = margin
    payload = json.dumps(record, separators=(',', ':'), allow_nan=False)
    assert '<' not in payload
    template = Path(__file__).with_name('frozen_alarm_page.html.in').read_text()
    assert template.count('__RESULTS__') == 1
    document = template.replace('__RESULTS__', payload)
    (directory/'comparison.html').write_text(document)
    print('One offline page with', len(record['cases']), 'diagnoses in', len(document.encode()), 'bytes')


if __name__ == '__main__':
    build(Path(sys.argv[1]))
