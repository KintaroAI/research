"""F104. Account for the effects of assigning different rows and compare replay drift."""
from pathlib import Path
import json
import sys

import numpy as np
import torch


def gap(src,out):
    diffs = {}
    for n,ref in ((7500,'split'),(10000,'pair')):
        a,b = [torch.load(d/f'{k}-{n}.pt',map_location='cpu',weights_only=True)
               for d,k in ((src,ref),(out,'compete'))]
        diffs[str(n)] = [max(float((x-y['model'][k]).abs().max()) for k,x in w['model'].items())
                         for w,y in zip(a,b)]
    with np.load(src/'pair.mix-real.npz') as f:
        old = np.take_along_axis(f['probs'],f['ids'][...,None],2)
    changes = {}
    with np.load(out/'compete-10000-scores.npz') as f:
        p = torch.from_numpy(f['rolling_logits']).softmax(-1).mean(2).numpy()
        new = np.take_along_axis(p,f['rolling_ids'][...,None],2)
    changes['original_bpc'] = -np.log2(old.astype(float)).mean()
    changes['new_bpc'] = -np.log2(new.astype(float)).mean()
    changes['mean_abs_target_prob_change'] = np.abs(new-old).astype(float).mean()
    return dict(max_abs_weight_changes=diffs,rolling=changes)


def decomposition(out):
    """Positive benefit of mixing is the Jensen gap between individual and combined losses."""
    scores = json.loads((out/'summary.json').read_text())['arms']
    rows = {}
    for suffix in ('','_self','_parent'):
        a,b = [scores[base+suffix] for base in ('compete','random')]
        individual_cost = (a['left']+a['right']-b['left']-b['right'])/2
        mix_gain = a['diversity']-b['diversity']
        np.testing.assert_allclose(individual_cost-mix_gain,a['raw']-b['raw'],atol=1e-9)
        rows[suffix or 'plain'] = dict(competitive_individual_cost=individual_cost,
                                       extra_mixing_benefit=mix_gain,
                                       competitive_net_gain=mix_gain-individual_cost)
    return rows


if __name__=='__main__':
    src,out = map(Path,sys.argv[1:3])
    result = dict(replay=gap(src,out),compared_to_random=decomposition(out))
    (out/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result)
