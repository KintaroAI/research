"""Read-only V489 sensitivity check. Recount consumed bytes from archived traces."""
from pathlib import Path
from hashlib import sha256
import json
import sys

import numpy as np


def inspect(folder):
    verified = json.loads((folder/'verified.json').read_bytes())
    results = {}
    for condition, readers in verified['results'].items():
        size, reads = {}, {}
        for name, rec in readers.items():
            data = (folder/condition/f'{name}.bin').read_bytes()
            trace = folder/condition/f'{name}.npz'
            assert sha256(data).hexdigest() == rec['sha256']
            assert sha256(trace.read_bytes()).hexdigest() == rec['audit_sha256']
            addresses = np.frombuffer(data, '<u4', 1153).astype(np.int64)
            assert addresses[0] == 4612 and addresses[-1] == rec['file_bytes'] == len(data)
            size[name] = np.diff(addresses)
            with np.load(trace) as saved:
                reads[name] = saved['touched'].astype(np.int64)
            assert reads[name].shape == (1152, 12)
            assert reads[name].mean() == rec['touch']['all']['mean']
            assert reads[name][:,:8].mean() == rec['touch']['point']['mean']
        charges = np.full(1152, 4)
        charges[0] += 4
        saving = size['Full']-size['Index']-charges
        assert saving.min() == verified['comparisons'][condition]['minimum_saved']
        row = results[condition] = dict(minimum=int(saving.min()))
        for task, cols in (('point',slice(8)), ('all',slice(12))):
            delta = (reads['Full']-reads['Index'])[:,cols]
            assert delta.mean() == verified['comparisons'][condition]['reads']['Full'][task]['mean_saved']
            # Full has a one-byte group map lookup that is always the identity.
            row[task] = dict(full_minus_index=float(delta.mean()),
                             without_map=float(delta.mean()-1),
                             strict_wins_without_map=int((delta>1).sum()),
                             total=int(delta.size))
    return results


if __name__ == '__main__':
    print(json.dumps(inspect(Path(sys.argv[1])), indent=2))
