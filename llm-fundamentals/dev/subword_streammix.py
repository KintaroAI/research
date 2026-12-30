"""F395. Replay two-view mixtures from verified rolling-bank likelihoods on CPU."""
from pathlib import Path
import sys
import numpy as np

from audit257 import digest,load
from audit329 import arrays
from subword_common import observations,write
import streambank_plan as bank
import streammix_probe as probe

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00383-subword-streammix.json'
CODE = ('subword_streammix','streammix_probe','test_subword_streammix','audit395',
        'audit257','audit329','subword_common','hedge_probe','donor_probe','streambank_plan')
PINS = {'389':'be8d1da817f13b7bafc06e9946dc2c586299d282b6e872567ec037099bc2cdc3',
        '392':'f0a3fc166c5956c9446bcdcce7bbbc14fe8d51b3f2c446d8234f6721b3f9614e'}
eq = np.testing.assert_array_equal


def inputs(root):
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    p = {'389':root/'exp_00389/001_streambank','392':root/'exp_00392/001_donor'}
    previous = {}
    for key,d in p.items():
        assert digest(d/'verified.json')==PINS[key]
        r = previous[key] = load(d/'verified.json')
        assert r==load(d/'scores.json') and digest(d/'setup.json')==r['setup']
        cfg = load(d/'setup.json')
        assert cfg['f386']==bank.F386
        for tag,h in cfg['code'].items():
            assert digest(HERE/(tag+'.py'))==h
        for tag,h in r['raw'].items():
            assert digest(d/(tag+'.npz'))==h
    tree = load(p['389']/'setup.json')
    assert tree['frozen'][0]==load(p['392']/'setup.json')['reader']
    settings = dict(pins=PINS,spec_sha256=digest(SPEC),np=np.__version__,
                    code={k:digest(HERE/(k+'.py')) for k in CODE})
    return settings,p,previous


def earlier(d,score):
    a = arrays(d/'reads.npz')
    for tag,choice in [('Tree','accepted'),('Rare','literal')]:
        for policy in probe.POLICIES:
            cost,_ = probe.old.mix(a['suffix'],a[tag],a[choice],policy)
            delta = (a['suffix']-cost).mean(1)
            for condition in probe.CONDITIONS:
                result = score['methods'][tag+policy][condition]
                ix = a[condition]
                assert delta[ix].mean()==result['saved']
                assert int(a[choice][ix].sum())==result['opened']
    print('Reproduced all six F392 methods in both conditions',flush=True)


def wave(path,r,w,meta,frame,hard_only):
    name = f'r{r}-w{w}'
    costs = arrays(path/(name+'-reads.npz'))
    x = dict(suffix=costs['suffix'])
    n = len(x['suffix'])
    selected = {}
    with np.load(path/(name+'-choices.npz')) as z:
        for k,v in frame.items():
            eq(v,z[k])
        for tag,source in probe.ROUTES.items():
            order = z[tag.lower()].reshape(n,4)
            picked = z[source+'-rank']
            assert picked.min()>=0 and picked.max()<2
            row = np.arange(n)
            ix = order[row,picked]
            local = frame['bank'][row//(n//2),ix]
            selected[tag+'-record'] = frame['live'][local]
            x[tag+'-accept'] = z[source+'-accepted']
            for key in ['forced','direct']:
                x[tag+'-'+key] = costs[source+'-'+key]
    mixed = probe.replay(x,hard_only)
    # Reveal labels only after all probabilities and decisions are fixed.
    labels,yes,no = bank.visibility(frame,len(meta))
    query = frame['query'].ravel()
    eq(query[yes],query[no])
    for record in selected.values():
        assert not (record[no]==query[no]).any()
    eq(x['suffix'][yes],x['suffix'][no])
    return dict(query=query,missing=labels<0,delay=meta[query,2],
                gap=bank.gaps(meta,r)[query],**x,**selected,**mixed)


def replay(folder,score,hard_only):
    meta,frames = bank.schedule(False)
    eq(meta,arrays(folder/'schedule.npz')['meta'])
    batches = [wave(folder,r,w,meta,f,hard_only)
               for r in range(3) for w,f in enumerate(frames)]
    result = probe.order(batches)
    earlier = arrays(folder/'table.npz')
    for tag,source in probe.ROUTES.items():
        mask = result[tag+'-accept']
        assert probe.old.positions(mask.ravel(),'Hard')==score['positions'][source]['logical']
        picked = result[tag+'-record']==result['query']
        eq(picked[:,0],earlier[source+'-winner'])
        eq(mask[:,0]&picked[:,0],earlier[source+'-correct'])
        eq(mask[:,1],earlier[source+'-missing'])
        gains = (result['suffix']-result[tag+'Hard']).mean(-1)
        eq(gains[:,0],earlier[source+'-saved'])
        eq(-gains[:,1],earlier[source+'-harm'])
    print('Replayed both hard decisions on 23,040 trials, all 32 target costs exact',flush=True)
    return result


def main(mode,out,root):
    assert mode in ('preflight','run','verify')
    cfg,p,saved = inputs(root)
    pilot = mode=='preflight'
    if pilot:
        out.mkdir(exist_ok=True,parents=True)
        probe.old.controls()
        earlier(p['392'],saved['392'])
    else:
        setup = load(out/'setup.json')
        assert all(z['value']==0 for z in setup.pop('observations')) and setup==cfg
    fields = replay(p['389'],saved['389'],pilot)
    if pilot:
        gates = dict(archives=2,stories=3840,schedule=18,paired=11520,prior=6,hard=1474560,
                     normalization=3,causality=3,positions=2,decision=probe.tests())
        cfg.update(observations=observations(SPEC,{key:(0,v) for key,v in gates.items()}))
        write(out/'setup.json',cfg)
        return
    scores = probe.summary(fields)
    path = out/'views.npz'
    if mode=='run':
        with path.open('xb') as f:
            np.savez(f,**fields)
    else:
        with np.load(path) as z:
            assert set(z.files)==set(fields)
            for k,v in fields.items():
                eq(z[k],v,strict=True)
    scores.update(raw={'views':digest(path)},setup=digest(out/'setup.json'))
    if mode=='run':
        write(out/'scores.json',scores)
    else:
        assert scores==load(out/'scores.json')
        write(out/'verified.json',scores)
    print('Primary',scores['decision'],'Secondary',scores['secondary'],flush=True)
    for k,v in scores['gaps'].items():
        print(k,v['primary'],v['effects']['Tree-Rare'],v['secondary'],v['effects']['Soft-Hard'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    main(sys.argv[1],*map(Path,sys.argv[2:]))
