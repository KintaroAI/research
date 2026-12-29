"""F163. Reserve four early keys without increasing F162's sixteen slots."""
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

import landmarks
import landmark_reference
import name_landmarks as previous
from crossed_graph import digest, write

SPEC = Path(__file__).resolve().parents[1]/'tasks/00151-prefix-keys.json'
RESERVED = {'Prefix': ('Capitals', 0), 'Middle': ('Capitals', 64), 'PrefixRandom': ('Random', 0)}
BASE = previous.ARMS
ARMS = BASE+tuple(RESERVED)
RANKS = landmarks._ranks
ORACLE = landmark_reference.select
INPUTS = previous.inputs
read = previous.read


@lru_cache(maxsize=32)
def ranks(t, device, start):
    values = RANKS(t,device).clone()
    values[start:start+4] += 2*t
    return values


def call(fun, tokens, arm, model=None):
    kind, pos = RESERVED.get(arm,(arm,None))
    args = (tokens,kind) if model is None else (model,tokens,kind)
    if pos is None:
        return fun(*args)
    with patch.object(landmarks,'_ranks',lambda t,d: ranks(t,d,pos)):
        return fun(*args)


def select(tokens,arm):
    return call(landmarks.select,tokens,arm)


def forward(model,tokens,arm):
    return call(landmarks.forward,tokens,arm,model)


def oracle(tokens,arm):
    """Independently reserve four slots by removing and prepending indices."""
    if arm not in RESERVED:
        return ORACLE(tokens,arm)
    kind, start = RESERVED[arm]
    chosen = ORACLE(tokens,kind).numpy().copy()
    x = tokens.cpu().numpy()
    t = x.shape[1]
    keys = np.arange(start,start+4)
    scores = np.broadcast_to(np.random.default_rng(162).permutation(t)[keys],(len(x),4)).copy()
    if kind == 'Capitals':
        upper = (x>=65)&(x<=90)
        for j,k in enumerate(keys):
            scores[:,j] += t*upper[:,max(0,k-3):k+1].any(axis=1)
    first = keys[np.argsort(-scores,axis=1)]
    for i in range(2,t//128):
        # The unique oldest nonempty band contains block zero.
        band = (i-1).bit_length()-1
        old = chosen[:,i,band]
        other = np.where((old>=start)&(old<start+4),16,np.arange(16))
        retain = np.take_along_axis(old, np.sort(other)[:,:12], axis=1)
        chosen[:,i,band] = np.concatenate((first,retain),axis=1)
    return torch.from_numpy(chosen)


def explicit(model,tokens,arm):
    if arm not in RESERVED:
        return landmark_reference.forward(model,tokens,arm)
    with patch.object(landmark_reference,'select',oracle):
        return landmark_reference.forward(model,tokens,arm)


def prior_check(folder):
    v = read(folder/'verified.json')
    assert v['setup']==digest(folder/'setup.json') and v['scores_sha']==digest(folder/'scores.json')
    assert v['verdict']=='pass'
    return v


@contextmanager
def use(prior):
    ref = prior_check(prior)
    def upstream(*args):
        info,*data = INPUTS(*args)
        assert all(info[k]==ref[k] for k in ('names','weights','inputs','validation','gpu','uuid','torch','code'))
        info.update(archive=digest(prior/'verified.json'),adapter=digest(Path(__file__)))
        return (info,*data)
    with patch.multiple(previous, SPEC=SPEC, ARMS=ARMS, inputs=upstream,
                        landmarks=SimpleNamespace(select=select,forward=forward),
                        reference=SimpleNamespace(select=oracle,forward=explicit)):
        yield ref


def setup(out, cache, short, names):
    def save(path,info):
        # F162 runs independent sorting and equivalence across all non-full arms.
        assert path==out/'setup.json'
        check = next(x for x in info['observations'] if x['group']=='selected keys')
        check['count'] = 544*4*(len(ARMS)-1)
        # F162 labels its four-arm diagnostics with a literal eight.
        # Require the entire expanded grid before deriving the sample size.
        pilots = info['pilot']
        assert set(pilots) == {seed+' '+a for seed in previous.SEEDS for a in ARMS}
        for row in info['observations']:
            if row['group'] in ('near pilot','future edits','explicit FP64'):
                row['count'] = len(pilots)
        start = time.monotonic()
        _,_,_,ids,_,_ = previous.inputs(cache,short,names)
        x = ids.flatten(0,2).long().cuda()
        errors = 0
        for arm,(_,first) in RESERVED.items():
            keys = select(x,arm)[:,2:].flatten(2)
            for k in range(first,first+4):
                errors += int(((keys==k).sum(-1)!=1).sum())
        info['observations'].append(dict(metric='errors',group='reserved keys',value=errors,count=len(x)*3))
        info['seconds'] += time.monotonic()-start
        write(path,info)
    with patch.object(previous,'write',save):
        previous.setup(out,cache,short,names)


def block_interval(delta):
    assert delta.shape == (256,)
    blocks = delta.reshape(64,4).mean(1)
    indices = np.random.default_rng(163).integers(0,64,(5000,64))
    return dict(mean=float(blocks.mean()),ci95=np.percentile(blocks[indices].mean(1),[2.5,97.5]).tolist())


def validation(model, data, entry, arm):
    losses = []
    hits = []
    for batch in data.long().split(8):
        a,b = batch[:,:-1],batch[:,1:]
        z = forward(model,a,arm).double()
        nats = z.logsumexp(-1)-z.gather(-1,b.unsqueeze(-1)).squeeze(-1)
        losses.extend((nats.mean(-1)/np.log(2.)).tolist())
        hits.extend((z.argmax(-1)==b).sum(-1).tolist())
    assert hits==entry['hits'] and len(losses)==256
    np.testing.assert_allclose(losses,entry['losses'],atol=2e-6,rtol=0)
    return np.asarray(losses)


def decisions(fits, losses, both):
    changes = {a:block_interval(losses[a]-losses['Prefix']) for a in ('Full','Capitals','Middle','PrefixRandom')}
    draws = np.random.default_rng(162).integers(0,128,(5000,128))
    contrasts = []
    for j in range(4):
        s = slice(j*128,(j+1)*128)
        diff = both['Prefix'][s].astype(float)-both['PrefixRandom'][s]
        contrasts.append(dict(gain=float(diff.mean()),ci95=np.percentile(diff[draws].mean(1),[2.5,97.5]).tolist()))
    retain = fits['Prefix']['stats'][2]['both']/fits['Full']['stats'][2]['both']
    gain = all(changes[a]['mean']>=.05 and changes[a]['ci95'][0]>0 for a in ('Capitals','Middle'))
    recovers = gain and changes['Full']['mean']>=-.05 and retain>=.75
    names = contrasts[2]['gain']>=.10 and contrasts[2]['ci95'][0]>0
    return dict(ordinary=bool(recovers),names=bool(names),retained=retain,contrasts=contrasts,changes=changes)


def verify(out,cache,short,names,ref):
    start = time.monotonic()
    result = {}
    def capture(path, data):
        assert path==out/'verified.json'
        result.update(data)
    # Keep the F162 checks, then compute the additional contrasts before writing.
    with patch.object(previous,'write',capture):
        previous.verify(out,cache,short,names)
    assert result.pop('verdict')=='pass'
    raw = read(out/'scores.json')
    data = previous.base.rows(cache,'validation')
    _,rows,_,_,_,fits = previous.inputs(cache,short,names)
    reports = {}
    for label,m in result['fits'].items():
        model = previous.probe.reader(short,fits,label).eval().cuda()
        losses,both = {},{}
        for arm,f in m.items():
            if arm in BASE:
                old = ref['fits'][label][arm]
                assert abs(f['bpb']-old['bpb'])<1e-5
                assert [z['both'] for z in old['stats']]==[z['both'] for z in f['stats']]
            item = raw['fits'][label][arm]
            losses[arm] = validation(model,data,item['validation'],arm)
            both[arm] = previous.audit.outcomes(item['scores'],rows)['both']
            f['fp64_bpb'] = float(losses[arm].mean())
        reports[label] = decisions(m,losses,both)
        print(label,reports[label])
    result['seconds'] += time.monotonic()-start
    assert result['seconds']<=600
    verdicts = {k:sum(r[k] for r in reports.values()) for k in ('ordinary','names')}
    result.update(comparisons=reports,verdicts=verdicts)
    write(out/'verified.json',result)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out, cache, short, names, prior = map(Path,sys.argv[2:])
    out.mkdir(exist_ok=True,parents=True)
    with torch.inference_mode(), previous.normalized(capacity=2048), use(prior) as ref:
        args = out,cache,short,names
        if sys.argv[1]=='verify':
            verify(*args,ref)
        else:
            dict(setup=setup,run=previous.run)[sys.argv[1]](*args)
