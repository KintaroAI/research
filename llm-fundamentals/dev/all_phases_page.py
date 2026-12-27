"""F00061. Every observed update and copy total in one offline viewer."""
import base64
import json
from pathlib import Path

import numpy as np


def render(out):
    report = json.loads((out/'summary.json').read_text())
    data = dict(passed=report['passed'], stages=report['stages'], scores={})
    with np.load(out/'scores.npz', allow_pickle=False) as stored:
        for name in stored.files:
            # Share long prefixes physically. Preserve double precision, including
            # small rounding differences when a copy is first initialized.
            column = stored[name][:, 17:].astype('<f8')
            raw = base64.b64encode(column.tobytes()).decode('ascii')
            np.testing.assert_array_equal(np.frombuffer(base64.b64decode(raw), '<f8'),
                                          column.ravel())
            data['scores'][name] = raw
    page = Path(__file__).with_name('all_phases.html.in').read_text()
    payload = json.dumps(data, separators=(',', ':'), allow_nan=False)
    assert '</' not in payload and page.count('/*DATA*/') == 1
    (out/'comparison.html').write_text(page.replace('/*DATA*/', payload))
