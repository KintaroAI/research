"""F424. Separate a literal ID and measure what travels in the other position."""
import numpy as np
import torch
from torch.nn import functional as F
import listener_adapter as bridge
from subword_common import Step

ARMS = ('WR', 'RW', 'WW', 'Permute', 'First', 'Overlap',
        'Tree', 'CopyTree', 'PoolDirect', 'TreeDirect')
DIRECT = ('PoolDirect', 'TreeDirect')
TREES = ('Tree', 'CopyTree', 'TreeDirect')
PERM = np.random.default_rng(4241).permutation(256)


def overlap(ids):
    """Two leaves share only ID eight. Neither sees the literal ID sixteen."""
    assert ids.ndim == 2 and ids.shape[1] == 16
    return torch.cat((ids[:, :8], ids[:, 7:15]), 1)


@torch.no_grad()
def raw(name, lm, writers, ids, wires=None):
    """Return both unscaled slots with no target information."""
    if name in TREES:
        if wires is None:
            label = 'Copy' if name == 'CopyTree' else 'Split'
            wires = bridge.messages(label, lm, writers[label], overlap(ids))
        return torch.stack((wires.float().mean(1), lm.table(ids[:, -1])), dim=1)
    if name == 'First':
        return torch.stack((lm.table(ids[:,1:]).mean(1), lm.table(ids[:,0])), dim=1)
    if name == 'Overlap':
        return torch.stack((writers['Split'].base.table(overlap(ids)).mean(1),
                            lm.table(ids[:, -1])), dim=1)
    if name in ('Permute', 'PoolDirect', 'Pool'):
        x = bridge.simple('Pool', lm, ids)
        if name == 'Permute':
            return x.index_select(-1, torch.as_tensor(PERM, device=ids.device))
        return x
    assert name in ('WR','RW','WW')
    a, b = (lm.table if i == 'R' else writers['Split'].base.table for i in name)
    return torch.stack((a(ids[:, :-1]).mean(1), b(ids[:, -1])), dim=1)


def rms(rows):
    return rows.double().square().mean((0,2)).sqrt()


def scale(name, lm, writers, calib):
    assert len(calib) == 4096
    ref = rms(raw('Pool', lm, writers, calib))
    current = rms(raw(name, lm, writers, calib))
    ratio = (ref/current).float()
    assert torch.isfinite(ratio).all() and (ratio > 0).all()
    return ratio, current.cpu().tolist()


@torch.no_grad()
def encode(name, lm, writers, ids, ratio):
    return torch.cat([(raw(name,lm,writers,x)*ratio[None,:,None]).half()
                      for x in ids.split(1024)])


def read(name, model, lm, table, literal):
    soft = model(table)
    if name not in DIRECT:
        return soft
    history = F.normalize(soft.mean(1), dim=1)*model.length
    return torch.stack((history, lm.table(literal)), dim=1)


def updater(name, model, lm, messages, data, sample):
    def objective(net, idx):
        x = data.index_select(0, idx)
        prefix = read(name, net, lm, messages.index_select(0,idx), x[:,15])
        y = x[:,16:]
        z = bridge.predict(lm, prefix, y)
        return (F.cross_entropy(z.float().flatten(0,1), y.flatten()),)
    return Step(model, sample, objective)


def gate(a):
    simple = ('Split','Last','ending')
    strict = simple+('strict','neither')
    if (min(a[k]['mean'] for k in simple)<.02 or
            min(a[k]['mean'] for k in strict)<=0 or a['Pool']['mean']<-.02):
        return 'negative'
    if min(a[k]['ci95'][0] for k in strict)<=0 or a['Pool']['ci95'][0]<=-.02:
        return 'inconclusive'
    return 'success'


def summary(scores, d):
    from listener_score import bootstrap
    report = {}
    direct = {k:s['direct'] for k,s in scores.items()}
    for k, z in direct.items():
        first = z[:, :8]
        delta = scores[k]['ending'][:, :8]-first
        report[k] = dict(immediate=float(first.mean()), first=float(z[:,0].mean()),
                         delayed=float(z[:,8:].mean()), strict=float(first[d['strict']].mean()),
                         same_end=float(delta[d['eligible']].mean()),
                         neither=float(delta[d['neither']].mean()))
    story, cluster = {}, {}
    comparisons = dict(Tree=['Overlap','CopyTree'], TreeDirect=['Tree','PoolDirect'],
                       Overlap=['WR'], WW=['WR','RW'])
    for k in ARMS:
        x = direct[k][:,:8]
        for baseline in ['Pool','Split','Last']+comparisons.get(k, []):
            story[k,baseline] = ((direct[baseline][:,:8]-x).sum(1), np.full(len(x),8))
        if k in ('Tree','TreeDirect'):
            story[k,'strict'] = ((direct['Last'][:,:8]-x).sum(1)*d['strict'], d['strict']*8)
            for tag,m in [('neither',d['neither']),
                          ('ending',np.broadcast_to(d['eligible'][:,None],x.shape))]:
                cluster[k,tag] = (((scores[k]['ending'][:,:8]-x)*m).sum(1), m.sum(1))
    effects = {k:{} for k in ARMS}
    for block in [bootstrap(story,4182), bootstrap(cluster,4183,d['cluster'])]:
        for (k,field), value in block.items():
            effects[k][field] = value
    same = all(abs(v)<.02 for v in effects['Permute']['Pool']['ci95'])
    return dict(summary=report, effects=effects, permutation=same,
                decision=gate(effects['Tree']), direct=gate(effects['TreeDirect']))
