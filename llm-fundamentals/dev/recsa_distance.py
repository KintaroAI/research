"""F431. Long inputs with and without an interruption between cue and answer."""
from pathlib import Path
import sys
import numpy as np
import torch
import triton

import recsa_interrupt as prompt
import recsa_kernel as fast
import recsa_adapt as fit
from subword_common import HERE,digest,load,write,observations

SPEC = HERE.parent/'tasks/00419-recsa-distance.json'
MODULES = list(dict.fromkeys(fit.MODULES+fast.MODULES+[
    'recsa_interrupt','recsa_distance','test_recsa_distance','audit431']))
ev = fit.ev


def interval(delta):
    rng = np.random.default_rng(4312)
    means = delta[rng.integers(len(delta),size=(5000,len(delta)))].mean(1)
    return [float(delta.mean()),*np.quantile(means,[.025,.975]).tolist()]


def describe(raw,anchor):
    a,b,c,d = raw['scores'].reshape(-1,4).T
    wins = ev.wins(raw)
    signal = (a-b+d-c)/2
    out = dict(wins=int(sum(wins)),change=interval(wins-anchor),
               stayed=int((wins*anchor).sum()),mean=float(signal.mean()),median=float(np.median(signal)))
    if 'hit' in raw:
        any_hit = raw['hit'].any((2,3))
        both = any_hit.all(1)
        out.update(opened=int(any_hit.sum()),both=int(both.sum()),solved_both=int((wins*both).sum()))
    return out


def decision(anchor,lead,gap,delta_lead,delta_gap):
    verdict = {k:('success' if 2*gap[k]>=v and 5*lead[k]>=4*v else 'negative')
               for k,v in anchor.items()}
    verdict['advantage'] = 'neither'
    if delta_gap[0]>=.1 and delta_gap[1]>0 and delta_lead[0]>=-.05:
        verdict['advantage'] = 'Learned'
    if delta_gap[0]<=-.1 and delta_gap[2]<0 and delta_lead[0]<=.05:
        verdict['advantage'] = 'Dense'
    return verdict


def baseline(panel,model,pools):
    _,x,q,tgt,cue,_ = panel
    return prompt.evaluate(model,x.cpu().numpy().reshape(-1,2,1024),q[::2].cpu().numpy(),
                           cue[::2].cpu().numpy(),tgt[::2].cpu().numpy(),pools)


def sources(spec,modules,f257,cache,f228,f242,f258,f415,f423,f420):
    setup,panel,_ = fit.first.inputs(spec,modules,f257,cache,f228,f242,f258)
    setup['triton'] = triton.__version__
    for name,folder in [('f415',f415),('f420',f420),('f423',f423)]:
        old = load(folder/'verified.json')
        assert old==load(folder/'scores.json') and old['setup']==digest(folder/'setup.json')
        previous = load(folder/'setup.json')
        assert all(setup['code'][k]==v for k,v in previous['code'].items())
        assert setup['device_id']==previous['device_id']
        setup[name] = digest(folder/'verified.json')
    assert load(f423/'setup.json')['triton']==triton.__version__
    assert load(f415/'verified.json')['stages'][1]==digest(f415/'phase2.pt')
    pools = fit.first.fit.fresh().requires_grad_(False)
    pools.load_state_dict(torch.load(f415/'phase2.pt',weights_only=True))
    models = {}
    for arm in prompt.ARMS:
        path = f420/f'{arm}-800.pt'
        expected = load(f420/'verified.json')[arm]
        assert digest(path)==expected['checkpoints'][-1] and expected['raw']==digest(f420/(arm+'.npz'))
        models[arm] = (ev.load_reader(path),pools if arm=='Learned' else None)
    return setup,panel,models


@torch.no_grad()
def qualify(panel,models,data,f420):
    q_end = prompt.controls(data)
    changed = {}
    for arm,(model,pools) in models.items():
        prior = ev.wins(np.load(f420/(arm+'.npz')))
        raw = baseline(panel,model,pools)
        changed[arm] = int((ev.wins(raw)!=prior).sum())
        assert changed[arm]<=5
        ids = panel[1][:4]
        q = panel[2][:4]
        alt = ids.clone()
        pos = torch.arange(4,device='cuda'),q+1
        alt[pos] = (ids[pos]+100)%10000
        z,a = prompt.batch_read(model,ids,q,pools,True)
        zz,b = prompt.batch_read(model,alt,q,pools,True)
        assert torch.equal(z,zz) and (pools is None or torch.equal(a,b))
    print('Anchor changes',changed,'end positions',q_end)
    return dict(changed=changed,last=q_end,observations=observations(SPEC,dict(
        sources=(0,3),anchor=(0,1024),isolation=(0,8),placement=(0,384),paired=(0,5))))


def summarize(records):
    anchor = {k:ev.wins(v) for k,v in records['Base'].items()}
    out = {}
    for name,rows in records.items():
        out[name] = {k:describe(v,anchor[k]) for k,v in rows.items()}
        out[name]['diff'] = interval(ev.wins(rows['Learned'])-ev.wins(rows['Dense']))
    def counts(k):
        return {a:out[k][a]['wins'] for a in prompt.ARMS}
    out['decision'] = decision(counts('Base'),counts('Lead65536'),counts('Gap65536'),
                               out['Lead65536']['diff'],out['Gap65536']['diff'])
    return out


def main(mode,out,*args):
    setup,panel,models = sources(SPEC,MODULES,*args)
    f257,f420 = args[0],args[-1]
    data = prompt.make(panel,f257)
    out.mkdir(parents=True,exist_ok=True)
    if mode=='preflight':
        setup.update(qualify(panel,models,data,f420))
        write(out/'setup.json',setup)
        return
    prev = load(out/'setup.json')
    assert all(prev[k]==v for k,v in setup.items()) and all(r['value']==0 for r in prev['observations'])
    assert mode in ('run','verify')
    archive = {k:v for k,v in data.items() if k not in ('ids','text')}
    records = {}
    for n in (1024,*prompt.LENGTHS):
        for gap in ([False] if n==1024 else [False,True]):
            name = 'Base' if n==1024 else ('Gap' if gap else 'Lead')+str(n)
            x,q,cue = prompt.extend(data,n,gap)
            records[name] = {}
            for arm,(model,pools) in models.items():
                raw = prompt.evaluate(model,x,q,cue,data['tgt'],pools)
                records[name][arm] = raw
                for k,v in raw.items():
                    archive[f'{name}_{arm}_{k}'] = v
                print(name,arm,int(ev.wins(raw).sum()),'of',len(q),flush=True)
    scores = summarize(records)
    path = out/'predictions.npz'
    if mode=='run':
        np.savez(path,**archive)
    else:
        previous = dict(np.load(path))
        assert set(previous)==set(archive)
        for k,v in archive.items():
            np.testing.assert_array_equal(previous[k],v)
    scores.update(setup=digest(out/'setup.json'),raw=digest(path),sentence=int(data['sentence'].sum()))
    if mode=='run':
        write(out/'scores.json',scores)
    else:
        assert scores==load(out/'scores.json')
    print(scores['decision'])


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
