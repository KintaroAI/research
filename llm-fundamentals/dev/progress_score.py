"""F119. Score a pair on its own and with the invited original, on identical training."""
import json
from pathlib import Path
import sys
import numpy as np

from own_progress import eligible, read, N, HISTORY, DURATION, CLOCK, OFFSETS, CASES, KINDS
from wake_score import mixture, original, OLD, SIZE, LOG, intervals
from absence_score import RANGES

PROBES = dict(RANGES,H=slice(2560,3066),changed=slice(3066,3572))


def serve(old, moving, saved, present, slices):
    """Mix before seeing a character. Practice uses the fully observed passage."""
    assert moving.shape == old.shape == saved.shape == (len(present),128)
    assert np.isfinite(old).all() and np.isfinite(moving).all() and np.isfinite(saved).all()
    win = present & (saved.sum(axis=1,dtype=float) < moving.sum(axis=1,dtype=float))
    pair = moving[:,32:].mean(axis=1,dtype=float)/LOG
    bank = np.empty(len(present),float)
    for active in (False,True):
        sel = present == active
        if not sel.any():
            continue
        readers = (old,moving,saved) if active else (old,moving)
        matrix = np.stack([x[sel,32:] for x in readers],axis=-1)
        if active:
            pair[sel] = mixture(matrix[:,:,1:])
        bank[sel] = mixture(matrix)
    scores = {}
    for k,sl in slices.items():
        exists = present[sl]
        def single(x):
            return float(x[:,32:].mean(dtype=float)/LOG)
        scores[k] = dict(n=len(exists), available=int(exists.sum()), wins=int(win[sl].sum()),
                         pair=float(pair[sl].mean()), bank=float(bank[sl].mean()),
                         original=single(old[sl]), moving=single(moving[sl]),
                         saved=single(saved[sl][exists]) if exists.any() else None)
    return scores


def cost(arm, alarm, mask, all_rows):
    """Deployment, excluding measurement on probes and offline comparisons."""
    trial = arm in ('Always','Winner')
    present = all_rows['available']
    count = (alarm or N)//CLOCK if trial else 0
    temporary = 32*128*count
    targets = 128*(N+present)+temporary
    saved = all_rows['wins'] if arm=='Winner' else 0
    fixed = 32*int(mask.sum())+96*N
    return dict(targets=targets, extra_for_bank=fixed, trial_targets=temporary,
                snapshots=count+int(arm=='Store'), moving_updates=N-saved, saved_updates=saved,
                active_bytes=4*SIZE*(3+int(present>0)*(3 if arm=='Winner' else 1)),
                peak_bytes=4*SIZE*(3+int(arm!='None')*(3 if arm=='Winner' else 1)),
                extra_bank_weights=4*SIZE*4)


def evaluate(path, state, train, held, arm):
    t = state['alarm']
    offset = OFFSETS[state['case']]
    start = {'None':None,'Store':0}.get(arm,t)
    snapshot = {'None':None,'Store':0}.get(arm,state['snapshot'])
    winner = arm=='Winner' and eligible(t,offset)
    probes = {}
    for n in (None,offset,offset+DURATION,N):
        data = train if n is None else held
        indices,_ = original(data)
        old = data['originals'][np.arange(len(indices)),:,indices]
        if n is None:
            old = old[HISTORY:]
        a = data['moving' if n is None else f'moving_{n}'].copy()
        b = a.copy() if snapshot is None else data[f'saved_{snapshot}'].copy()
        present = np.arange(len(a)) if n is None else np.full(len(a),n)
        present = present>=start if start is not None else np.zeros(len(a),bool)
        if winner and n is None:
            raw = np.load(path/'Winner/online.npy')
            a[t:],b[t:] = raw[:,:,0],raw[:,:,1]
        if winner and n is not None and n>=t:
            raw = np.load(path/'Winner'/f'test_{n:05}.npy')
            a,b = raw[:,:,0],raw[:,:,1]
        if n is None:
            online = serve(old,a,b,present,intervals(offset))
        else:
            probes[str(n)] = serve(old,a,b,present,PROBES)
    return dict(online=online,probes=probes,
                cost=cost(arm,t,train['mask'][HISTORY:],online['all']))


def decide(arms, t, offset):
    if 'Winner' not in arms:
        return dict(timely=False,passed=False,protect=False,practice=False,old=None)
    a = arms['Winner']
    b,m,e = a['probes'].values()
    _,mid,end = arms['Always']['probes'].values()
    before,unprotected,_ = arms['None']['probes'].values()

    def loss(p,k='H'):
        return p[k]['pair']

    online = a['online']
    checks = dict(timely=t is not None and offset<t<=offset+128,
                  acquire=loss(b,'changed')-loss(m,'changed')>=.03,
                  keep=max(loss(m),loss(e))<=loss(b)+.03,
                  retain=loss(e,'changed')<=loss(m,'changed')+.03,
                  match=loss(m,'changed')<=loss(mid,'changed')+.03,
                  final=loss(e)<=loss(end)+.03,
                  change=loss(online,'change')<=loss(arms['Always']['online'],'change')+.03,
                  back=loss(online,'back')<=loss(arms['Always']['online'],'back')+.03,
                  first=loss(online,'return')<=loss(arms['Store']['online'],'return')+.03)
    checks['passed'] = all(checks.values())
    checks['protect'] = loss(unprotected)>max(loss(before),loss(m))+.03
    checks['practice'] = loss(end,'changed')>max(loss(mid,'changed'),loss(e,'changed'))+.03
    checks['old'] = all(p[k]['bank'] <= p[k]['original']+.03 for p in (m,e) for k in OLD)
    return checks


def case(path):
    state = read(path/'state.json')
    t,offset = state['alarm'],OFFSETS[state['case']]
    with np.load(path/'train.npz') as z:
        train = dict(z)
    with np.load(path/'test.npz') as z:
        held = dict(z)
    arms = {k:evaluate(path,state,train,held,k) for k in ('None','Store','Always')}
    if t is None or eligible(t,offset):
        arms['Winner'] = evaluate(path,state,train,held,'Winner')
    return dict(offset=offset,alarm=t,snapshot=state['snapshot'],arms=arms,
                gates=decide(arms,t,offset))


def score(out):
    cases,plain = {},{}
    for order in ('SG','GS'):
        plain[order] = read(out/(order+'.json'))
        for kind in KINDS:
            for name in CASES:
                key = '/'.join([kind,order,name])
                cases[key] = case(out/key)
                print(key,cases[key]['gates'])
    quiet = all(p['trigger'] is None for p in plain.values())
    result = dict(plain=plain,cases=cases,silent=quiet,
                  passed=quiet and all(c['gates']['passed'] for c in cases.values()))
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    score(Path(sys.argv[1]))
