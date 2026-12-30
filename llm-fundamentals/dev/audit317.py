"""F317. CPU recount of old directions, new messages and qualified edit transfer."""
from pathlib import Path
import sys

import numpy as np

import audit288 as base
from audit288 import IDX,POS,TARGET,N,close,load,digest

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00305-subword-borrow.json'


def read(path):
    with np.load(path) as a:
        return dict(a)


def check_direction(ref,test,raw,own,donor,report,weights,eligible):
    before = base.vectors(donor['source'][:N],None)
    directions = base.meaning(before)
    x = base.vectors(own['Plain_wire'],None)
    direct = base.meaning(base.vectors(own['source'][:N],None))['Direct']
    close(report['alignment'],np.mean([a@b/(np.linalg.norm(a)*np.linalg.norm(b))
                                      for a,b in zip(direct,directions['Direct'],strict=True)]))
    base.baseline(test,raw['legacy'],report['legacy'])
    target = test[TARGET]
    exact = {k:(own[v]==target).all(1).astype(float) for k,v in [('Plain','Plain'),('own','Direct')]}
    for k in ('Direct','Inverse','Unrelated'):
        base.check_packet(x+np.repeat(directions[k],64,0),raw[k+'_wire'],None)
        z = raw[k]
        assert z.dtype==np.dtype('<u2') and z.shape==(N,8) and z.max()<10000
        hits = z==target
        noun = z[IDX,POS]
        match = hits[IDX,POS]
        same = noun==test[IDX,POS]
        destination = test[TARGET,POS] if k=='Direct' else test[IDX,POS]
        if k=='Unrelated':
            g = (IDX//512+2-IDX//128%2)%5
            destination = test[g*512+(IDX%512//256)*256+IDX%128,POS]
        record = report['scores'][k]
        exact[k] = hits.all(1).astype(float)
        for name,v in dict(exact=exact[k],noun=match,surround=hits.sum(1)-match==7,source=same,
                           changed=~same,direction_dest=noun==destination).items():
            base.groups(v,record[name])
        close(hits.mean(0),record['per_token'])
        close(hits[IDX,7-POS].mean(),record['other_position'])
        close(np.isin(z[:,0],ref[:,0]).mean(),record['copied_name'])
        close((z[:,1]==ref[0,1]).mean(),record['copied_verb'])
        close((noun!=own['Plain'][IDX,POS]).mean(),record['changed_from_read'])
        damage = (own['Plain']==test)&(z!=test)
        damage[IDX,POS] = False
        close(damage.any(1).mean(),record['new_damage'])
    ok = exact['Direct'].sum()>=1920
    for k in ('Inverse','Plain','own','Unrelated'):
        gain = exact['Direct']-exact[k]
        _,lower = base.interval(gain,weights,report['delta'][k])
        ok &= lower>-.05 if k=='own' else gain.sum()>=640 and lower>0
    assert report['decision']==('inconclusive' if not eligible else ('success' if ok else 'negative'))


def main(out,f257,f259,f263,f288,f296):
    r,meta = load(out/'verified.json'),load(out/'setup.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    spec = load(SPEC)
    assert meta['spec_sha256']==digest(SPEC) and spec['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for rule,o in zip(spec['input']+spec['control']+spec['measurement'],meta['observations'],strict=True):
        assert (rule['metric'],rule['group'])==(o['metric'],o['group'])
        assert rule['limit']==o['value']==0 and rule['min_count']<=o['count']
    for k,h in meta['code'].items():
        assert digest(HERE/(k+'.py'))==h
    for n,p in ((257,f257),(259,f259),(263,f263),(288,f288),(296,f296)):
        assert meta['f'+str(n)]==digest(p/'verified.json')
        prior = load(p/'verified.json')
        assert prior==load(p/'scores.json') and prior['setup']==digest(p/'setup.json')
        if n in (259,263,296):
            for name in (('Uniform','Freeze') if n==296 else ('Mean',)):
                for ext,field in [('.pt','weights'),('.npz','raw')]:
                    assert digest(p/(name+ext))==prior['updates'][name][field]
    for k,h in r['raw'].items():
        assert h==digest(out/(k+'.npz'))
    ref,test = base.check_panel(out,f257)
    assert base.matches(f257,ref,test)==meta['overlap']==r['overlap']
    weights = base.resample()
    for k in ('F259Mean','F263Mean','Uniform','Freeze'):
        a = meta['archive'][k]
        assert a['agreement']>=.99 and a['accuracy']>=.95
        close(a['agreement'],1-a['choice_diffs']/2048)
        raw = read(out/(k+'.npz'))
        arm = r['arms'][k]
        if k in ('F259Mean','F263Mean'):
            assert arm==load(f288/'verified.json')['arms'][k]
            for label,values in read(f288/(k+'.npz')).items():
                np.testing.assert_array_equal(values,raw[label])
        for label,v in meta['baseline'][k].items():
            assert v==arm[label]
        base.check_packets(raw,None,False,k=='F263Mean',arm)
        base.outcomes(ref,test,raw,weights,arm,False,k=='F263Mean')
        if k=='F259Mean':
            donor = raw
        else:
            eligible = arm['direct_pass'] and r['arms']['F259Mean']['direct_pass']
            check_direction(ref,test,read(out/(k+'-borrow.npz')),raw,donor,r['transfer'][k],weights,eligible)
    assert r['decision']==r['transfer']['Uniform']['decision']
    print('F317 independent packet recount passed',r['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==7
    main(*map(Path,sys.argv[1:]))
