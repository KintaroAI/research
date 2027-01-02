"""Open transfer controls shared by the event studies."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

LENGTHS = (8, 16, 32, 64)
RESERVED = {8: (), 16: (), 32: (1,), 64: (2, 5)}
FIELDS = (32, 8, 32)


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def gate(out, spec, observations):
    spec_data = json.loads(spec.read_text())
    expected = {(c['metric'], c['group']) for key in ('input','control','measurement')
                for c in spec_data[key]}
    assert expected == {(m,g) for m,g,_,_ in observations}
    dump(out/'qualification.json', dict(spec_sha256=sha(spec), observations=[
        dict(metric=m,group=g,count=int(count),value=float(value))
        for m,g,count,value in observations]))
    print('preflight', observations)


def configure(seed):
    torch.manual_seed(seed)
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = True
    return dict(device=torch.cuda.get_device_name(), seed=seed,
                torch=torch.__version__, numpy=np.__version__, cuda=torch.version.cuda)


def known(y):
    # A lossless, directly readable upper control of exactly the same shape.
    a = np.eye(512, dtype='f2')
    return (a[y[:,0]] + a[32+y[:,1]] + a[40+y[:,2]]).reshape(-1,2,256)


def undo(x):
    return np.column_stack([v.argmax(1) for v in np.split(x.reshape(-1,512),[32,40],1)])


def classify(y, p):
    same = p == y
    aligned = same[:,0] & same[:,2]
    swapped = (y[:,0] == p[:,2]) & (y[:,2] == p[:,0])
    # Mutually exclusive errors. Name errors take precedence.
    return dict(exact=same.all(1), swapped=swapped,
                other_names=~(aligned | swapped), wrong_object=aligned & ~same[:,1])


def cells(k, family, pos):
    yield 'all', np.ones(len(pos), bool)
    new = np.isin(pos, RESERVED[k])
    for f in range(4):
        for group, flag in [('seen',~new), ('new',new)]:
            take = (family==f) & flag
            if take.any():
                yield f'f{f}_{group}', take
    for i in range(k//8):
        yield f'pos{i}', pos==i


def stats(row, p, k):
    y = row['y']
    correct = p == y
    clusters, index = np.unique(row['pair'], axis=0, return_inverse=True)
    boot = np.random.default_rng(680).integers(len(clusters),size=(2000,len(clusters)))
    index = index.ravel()
    errors = classify(y,p)
    table = {}
    for group,take in cells(k,row['family'],row['pos']):
        assert (take.reshape(-1,4) == take[::4,None]).all()
        exact = errors['exact'][take]
        joint = exact.reshape(-1,4).all(1)
        counts = np.bincount(index[take])
        assert len(counts)==len(clusters) and counts.min()==counts.max()>0
        rates = np.bincount(index[take],weights=exact) / counts
        bounds = np.quantile(rates[boot].mean(1),[.025,.975])
        summary = dict(count=int(take.sum()), quartets=int(joint.sum()),
                       by_field=correct[take].sum(0).tolist(),
                       actor_first=int(exact.reshape(-1,4)[:,:2].sum()),
                       recipient_first=int(exact.reshape(-1,4)[:,2:].sum()),
                       pair_interval=bounds.tolist())
        summary.update({key:int(e[take].sum()) for key,e in errors.items()})
        assert sum(summary[key] for key in errors)==summary['count']
        table[group] = summary
    return table


def decision(results, arm):
    tests = {}
    for k in LENGTHS:
        summary = results[str(k)][arm]
        if k<=32:
            fam = [v for s,v in summary.items() if s.startswith(('f0_', 'f1_'))]
            den = sum(v['count'] for v in fam)
            tests[f'familiar{k}'] = sum(v['exact'] for v in fam)/den >= (.95 if k==8 else .90)
            if k==8:
                tests['four8'] = 4*sum(v['quartets'] for v in fam)/den >= .90
                for i in (2,3):
                    v = summary[f'f{i}_seen']
                    tests[f'held{i}'] = v['exact']/v['count'] >= .80
        else:
            for i in range(4):
                for where in ('seen','new'):
                    v = summary[f'f{i}_{where}']
                    tests[f'{i}_{where}64'] = v['exact']/v['count'] >= .75
                    if where=='new':
                        tests[f'four{i}64'] = 4*v['quartets']/v['count'] >= .60
    return dict(passed=all(tests.values()), checks=tests)


def targets(y):
    return torch.as_tensor(y,dtype=torch.long,device='cuda')


def answers(outputs):
    return torch.stack([part.argmax(-1) for part in outputs.split(FIELDS,dim=-1)],dim=-1)


def objective(logits, y):
    return sum(F.cross_entropy(part.float(),y[:,i])
               for i,part in enumerate(logits.split(FIELDS,dim=-1)))


class Readout(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.LayerNorm(512),nn.Linear(512,512),nn.GELU(),
                                 nn.Linear(512,512),nn.GELU(),nn.Linear(512,sum(FIELDS)))

    def forward(self,x):
        return self.net(x)
