"""F548. Independent audit of original deployment features, predictions and paired gates."""
from pathlib import Path
import sys

import numpy as np
import torch
import audit545 as old
from audit257 import digest,load
from audit548_fit import membership,training,PARTS

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00536-recsa-admitted.json'
eq = np.testing.assert_array_equal
BASE = ['Reference','Cosine','Overlap','Combine','Signal','Words','Exchange']


def results(archived,a,measure,record,state,root):
    ref = archived
    panel = root/'exp_00478/001_lexbank'
    source = np.load(panel/'sources.npz')
    for regime in ('Found','Forced'):
        check = {}
        for label in ('Fold','Rare'):
            names = measure['totals'][label]
            result = {k:np.zeros((3072,16),bool) for k in BASE}
            check[label] = result
            for i in (0,1):
                p = f'{label}_{i}_'
                q,bank = source['ask'][i],source['bank'][i]
                supported = np.isin(q,bank)
                for arm in BASE:
                    ids = ref[p+arm] if arm in BASE[:3] else a[p+regime+arm]
                    result[arm][q[supported]] = (bank[ids]==q[:,None])[supported]
        old.verify_metrics(measure['original'][regime],check,measure['original'][regime]['Fold']['decision'])
    draw = np.random.default_rng(5454).integers(1536,size=(5000,3072),dtype='i4')
    draw += np.repeat([0,1536],1536).astype('i4')
    for label in ('Fold','Rare'):
        names = measure['totals'][label]
        choices = {k:np.zeros((3072,16),bool) for k in names}
        bottom = {k:0 for k in names}
        for b in (0,1):
            p = f'{label}_{b}_'
            z = np.load(panel/f'b{b}-keys.npz')
            ids = ref[p+'ids']
            mat,q = old.unit(z['key']),old.unit(z['v'])
            exact = (mat[ids]*q[:,None]).sum(2)
            np.testing.assert_allclose(a[p+'exact'],exact,rtol=0,atol=1.e-12)
            rank = np.take_along_axis(ids,np.argsort(-exact,kind='stable',axis=1),axis=1)
            eq(a[p+'Exact'],rank)
            ask,bank = source['ask'][b],source['bank'][b]
            active = np.isin(ask,bank)
            for k in names:
                predicted = (ref if k in BASE else a)[p+k]
                if k not in BASE and k!='Exact':
                    reg = 'Forced' if k.startswith('Forced') else 'Found'
                    arm = k.removeprefix(reg).removeprefix('Last')
                    field = 'wrong' if arm=='Exchange' else 'x'
                    net = reg+'Combine' if arm=='Exchange' else k
                    mode = 'Combine' if arm=='Exchange' else arm
                    x = (ref[p+field]-record[reg+'_mean'])/record[reg+'_sd']
                    v = old.logits(x[:,:,PARTS[mode]],state[net])
                    np.testing.assert_allclose(v,a[p+k+'_scores'],rtol=0,atol=1.e-10)
                    eq(predicted,np.take_along_axis(ids,np.argsort(-v,kind='stable',axis=1),axis=1))
                eq(np.sort(predicted),np.sort(ids))
                bottom[k] += np.sum((predicted[:,:1]==rank[:,12:]).any(1))
                choices[k][ask[active]] = (bank[predicted]==ask[:,None])[active]
        assert bottom==measure['bottom'][label]
        def hit(name,width):
            return choices[name][:,:width].any(1)
        for k,v in names.items():
            assert v==[hit(k,d).sum() for d in (1,2,8,16)]
        for arm,items in measure['gains'][label].items():
            for width,expected in enumerate(items,1):
                d = hit('FoundCombine',width).astype(int)-hit(arm,width)
                lo,hi = np.quantile(d[draw].sum(1),[.025,.975])
                np.testing.assert_allclose(expected,[d.sum(),lo,hi,(d>0).sum(),(d<0).sum()])
        g = measure['gains'][label]['Exact']
        verdict = 'negative' if any(d[0]<30 for d in g) else (
                  'success' if all(d[1]>0 for d in g) else 'inconclusive')
        assert measure['decision']['useful'][label]==verdict
    rare = measure['totals']['Rare']
    bottom = measure['bottom']['Rare']
    gain = measure['gains']['Rare']['ForcedCombine']
    ok = gain[0][0]>=700 and gain[1][0]>=800
    ok &= all(rare['FoundCombine'][j]*10>=rare['Exact'][j]*9 for j in (0,1))
    ok &= bottom['ForcedCombine']-bottom['FoundCombine']>=3072
    ok &= measure['gains']['Fold']['ForcedCombine'][0][0]>=-30
    assert measure['decision']['recovery']==('negative' if not ok else (
           'success' if gain[0][1]>0 and gain[1][1]>0 else 'inconclusive'))
    assert measure['costs']==dict(mined=2453667840,fit_rows=786432,queries_per_family=6144,
                                   finalists=16,records=98304,record_bytes=256,fold_scores=1342)


def main(out,root):
    torch.set_num_threads(1)
    r = load(out/'verified.json')
    assert r==load(out/'scores.json')
    for k,name in [('setup','setup.json'),('raw','outputs.npz'),('fit','fit.npz')]:
        assert digest(out/name)==r[k]
    cfg = load(out/'setup.json')
    assert digest(SPEC)==cfg['spec_sha256'] and load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for k,h in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==h
    archive = root/'exp_00545/001_interaction'
    assert digest(archive/'verified.json')==cfg['f545']
    old.main(archive,root)
    inputs = dict(np.load(archive/'fit.npz'))
    record = dict(np.load(out/'fit.npz'))
    assert membership(record,inputs,root/'exp_00540/001_canopy')==cfg['support']
    state = training(out,record,inputs,r)
    results(dict(np.load(archive/'outputs.npz')),dict(np.load(out/'outputs.npz')),r,record,state,root)
    print('All-source membership, held-out losses, exact cosine, address transfer and decisions passed')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
