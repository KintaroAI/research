"""F107 post hoc. Hold winner IDs fixed and trace changed access by child ancestry."""
from pathlib import Path
import json
import sys

import numpy as np

from learning_score import SPLITS, allowed, route


def inspect(folder, report):
    with np.load(folder/'reference.npz') as ref:
        mask = allowed(ref['test'], report['cutoff'], 'Table')
    with np.load(folder/'Free.npz') as a, np.load(folder/'Table.npz') as b:
        free, table = a['test'][-1], b['test'][-1]
    base, _ = route(free, True)
    open_ids, open_loss = route(table, True)
    restricted, loss = route(table, mask)
    changed = restricted != open_ids
    assert np.array_equal(changed, restricted//2 != open_ids//2)
    # These source IDs belong only to the audit. Matching ancestry need not help.
    source = np.repeat([0,1,0,1], [1024,1024,256,256])
    right_pair = restricted//2 == source
    gap = loss-open_loss
    offsets = np.arange(len(table))

    def fixed(who):
        a = free[offsets, 32:, who].astype(float)
        b = table[offsets, 32:, who].astype(float)
        return (b-a).mean(1) / np.log(2)

    first, second = fixed(base), fixed(open_ids)
    audit = {}
    for key, selected in SPLITS.items():
        idx = offsets[selected]
        rows = idx[changed[idx]]
        blocked = rows[~right_pair[rows]]
        restored = rows[right_pair[rows]]
        check = report['tests']['4096']['matrix']['Table']['access'][key]
        assert check['changed'] == len(blocked)+len(restored)
        assert check['worse'] == np.sum(gap[rows] > 0)
        audit[key] = dict(held_free_ids=first[idx].mean(), held_table_ids=second[idx].mean(),
                          changed_under_free=int(np.sum(base[idx] != open_ids[idx])),
                          blocked=len(blocked), blocked_hurt=int(np.sum(gap[blocked] > 0)),
                          restored=len(restored), restored_helped=int(np.sum(gap[restored] < 0)))
    return audit


if __name__ == '__main__':
    out = Path(sys.argv[1])
    report = json.loads((out/'summary.json').read_text())
    result = {order:inspect(out/order, report[order]) for order in ('SG','GS')}
    target = out/'diagnostics.json'
    if target.exists():
        assert json.loads(target.read_text()) == result
    else:
        target.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    for order, checks in result.items():
        print(order, checks['new'])
