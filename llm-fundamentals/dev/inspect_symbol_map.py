"""F97 exploratory check. Decode each saved matrix without inference or learning."""
import hashlib
import io
import json
from pathlib import Path
import sys

import torch

SYMBOLS = ' abcdefghijklmnopqrstuvwxyz'
INVERSE = SYMBOLS.translate(str.maketrans('io', 'oi'))


def inspect(out):
    summary = json.loads((out/'summary.json').read_text())
    report = {}
    for key, order in summary['orders'].items():
        case = order['conditions']['io']
        checkpoint = (out/case['file']).read_bytes()
        assert hashlib.sha256(checkpoint).hexdigest() == case['sha256']
        states = torch.load(io.BytesIO(checkpoint), map_location='cpu', weights_only=True)['map']['states']
        rows = {}
        for point, state in states.items():
            m = state['mapping']
            assert m.shape == (27,27) and torch.isfinite(m).all()
            values, indices = m.topk(2, dim=1)
            assert (values[:,0] > values[:,1]).all()
            prediction = ''.join(SYMBOLS[i] for i in indices[:,0])
            rows[point] = dict(prediction=prediction,
                               match=sum(a == b for a,b in zip(prediction, INVERSE, strict=True)),
                               identity=prediction == SYMBOLS,
                               min_margin=float((values[:,0]-values[:,1]).min()))
        # Only an exact match permits reusing the existing inverse control.
        result = dict(points=rows)
        if rows['512']['prediction'] == INVERSE:
            target = order['inverse']['H']['inverse']
            result['projected_test'] = target
            result['projected_gap'] = target-case['arms']['full']['points']['512']['probes']['H']['assigned']
        report[key] = result
        print(key, [x['match'] for x in rows.values()], result.get('projected_gap'))
    (out/'map-audit.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    inspect(Path(sys.argv[1]))
