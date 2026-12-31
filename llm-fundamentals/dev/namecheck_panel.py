"""F502. Rebuild both F431 placements and pin the F496 and F498 ranking."""
import numpy as np
import torch

import subword_replay as replay
import recsa_eval as ev
import recsa_interrupt as prompt
from subword_common import HERE,load,digest

PINS = {
    258:'01a94285bab0d4ca75a999bf79d4ecc4a68f366086064fe7dd3fef2bf58b2fa4',
    431:'79f2a5a0fc8c61d37ac443b84145783b08d40a66055e87f8459ad4f631e79d99',
    496:'df7bb4c07f39dbd22c209d6fa95d43b7d2745c61f437abcd688af59087a956b2',
    498:'74f63254727dfc18e8883fadd3159b59c96244655111b074f96ff55b151059aa',
}
ORDER = ['Time8','Tree','Recent','Mean','Local']
eq = np.testing.assert_array_equal


def bind(f258,f431,f496,f498):
    for num,path in [(258,f258),(431,f431),(496,f496),(498,f498)]:
        assert digest(path/'verified.json') == digest(path/'scores.json') == PINS[num]
        report = load(path/'verified.json')
        status = report['training'] if num == 258 else report
        assert digest(path/'setup.json') == status['setup']
        cfg = load(path/'setup.json')
        for k,h in cfg['code'].items():
            assert digest(HERE/(k+'.py')) == h
        if num in (258,431):
            assert digest(path/'predictions.npz') == report['raw']
        if num == 258:
            assert digest(path/'rows.json') == report['rows']
        if num == 496:
            assert digest(path/'outputs.npz') == report['raw']
            assert report['ranking'] == ORDER
        if num == 498:
            assert digest(path/'fixed.json') == report['fixed']
            assert cfg['f496'] == PINS[496]
            for k,h in report['raw'].items():
                assert digest(path/(k+'.npz')) == h
            test = report['report']['complete']['tests']['head']
            assert test['prediction'] == test['comparisons']['kl']['order'] == ORDER


def inputs(f257,f435,f496,f498,f431,f258,f228,f242,cache):
    bind(f258,f431,f496,f498)
    cfg,model,_,anchor = replay.inputs(f257,f435)
    old = load(f496/'setup.json')
    assert all(old[k] == v for k,v in cfg.items() if k != 'device')
    cfg['previous_device'] = old['device']
    cfg.update({'f'+str(k):v for k,v in PINS.items()})
    panel = ev.panel(f257,cache,f228,f242)
    assert panel[0] == load(f258/'rows.json')
    base = prompt.make(panel,f257)
    raw = {k:base[k] for k in ('q','cue','chosen','insert','sentence','tgt')}
    with np.load(f431/'predictions.npz') as prior:
        for k,v in raw.items():
            eq(v,prior[k])
        for placement in ('Lead','Gap'):
            x,q,cue = prompt.extend(base,4096,placement=='Gap')
            eq(q, prior[placement+'4096_Dense_q'])
            eq(cue, prior[placement+'4096_Dense_cue'])
            eq((x[:,0] != x[:,1]).argmax(-1),cue)
            assert np.all((x[:,0] != x[:,1]).sum(-1) == 1)
            assert np.all(cue < q) and np.all(q+1 < 4096)
            if placement == 'Lead':
                eq(x[:,:,-1024:],base['ids'])
            else:
                eq(x[:,0,-1024:],x[:,1,-1024:])
            eq(x[np.arange(128)[:,None],np.arange(2),q[:,None]+1],
               np.repeat(base['tgt'][:,:1],2,1))
            raw.update({placement+'Text':x.astype('i2'),placement+'Q':q,placement+'Cue':cue})
    assert np.all(raw['sentence']) and len(np.unique(raw['chosen'])) == 128
    return cfg,model,anchor[0],raw


def cross_device(model,anchor,f496):
    price = replay.p.price(replay.p.forward(model,anchor[None,:-1],'Full'),anchor[1:])
    with np.load(f496/'outputs.npz') as old:
        eq(anchor[1:].cpu().numpy(),old['target'][0])
        drift = float(np.abs(price['bits']-old['Full_bits'][0]).max())
        changed = int((price['choice'] != old['Full_choice'][0]).sum())
    assert drift < .0001 and changed <= 1,(drift,changed)
    return dict(changed=changed,maximum=drift)
