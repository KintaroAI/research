"""F452. CPU reconstruction of interrupted inputs, retrieval, mixtures and decisions."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load
from audit444 import walk


def audit(out,f257,f431,f441):
    results = load(out/'verified.json')
    assert results==load(out/'scores.json')
    assert results['setup']==digest(out/'setup.json') and results['raw']==digest(out/'outputs.npz')
    raw = dict(np.load(out/'outputs.npz'))
    chosen = np.load(f431/'predictions.npz')['chosen']
    np.testing.assert_array_equal(np.setdiff1d(np.arange(512),chosen),raw['chosen'])
    lex = dict(np.load(f441/'pairs.npz'))
    text = np.memmap(f257/'train.bin',mode='r',dtype='<u2')
    np.testing.assert_array_equal(raw['text'].ravel(),text[360000000:365898240])
    assert results['sentences']==int(raw['sentence'].sum())
    draws = np.random.default_rng(4412).integers(384,size=(5000,384))
    def paired(a,b):
        diff = a-b
        return [diff.sum(),*np.quantile(diff[draws].sum(1),[.025,.975])]
    tables = {}
    for case in ('Lead4096','Gap4096','Lead16384','Gap16384'):
        pad = int(case.lstrip('GapLed'))-1024
        p = case+'_'
        part = {k[len(p):]:v for k,v in raw.items() if k.startswith(p)}
        ref = results[case]
        position = part['positions']
        for i,row in enumerate(raw['ids']):
            cut = raw['insert'][i] if case.startswith('Gap') else 0
            assert (not cut) or raw['cue'][i]+24<=cut<=raw['q'][i]-31
            seq = np.concatenate((row[:,:cut],np.stack([raw['text'][i,:pad]]*2),row[:,cut:]),axis=1)
            pos = raw['q'][i]+pad
            b0,b1 = part['borders'][i:i+2]
            c0,c1 = part['ends'][i:i+2]
            eligible = np.where((lex['labels'][seq[0,:-1]]!=0)&lex['complete'][seq[0,1:]])[0]
            near = eligible[(pos-eligible>=56)&(pos-eligible<512)]
            far = eligible[(eligible>=24)&(pos-eligible>=512)]
            np.testing.assert_array_equal(position[b0:b1],far)
            np.testing.assert_array_equal(part['near'][c0:c1],near)
            target = part['remote'][b0:b1].argmax()
            assert target+b0==part['exact'][i]
            assert b0+(target+len(far)//2)%len(far)==part['wrong'][i]
            key,cost = walk(part['keys'][b0:b1],part['queries'][i],'Group',0)
            assert key[0]+b0==part['tree'][i] and cost==part['work'][i]
            for arm,j in [('Recent',None),('Copy','exact'),('Single','exact'),('Wrong','wrong'),('Tree','tree')]:
                row = seq[:,pos-1023:pos+1].copy()
                if j:
                    index = position[part[j][i]]
                    radius = 0 if arm=='Single' else 24
                    row[:,967-radius:968+radius] = seq[:,index-radius:index+radius+1]
                np.testing.assert_array_equal(row,part[arm+'_ids'][i])
        near = np.array([max(part['local'][a:b],default=-2.) for a,b in zip(part['ends'][:-1],part['ends'][1:])])
        empty = np.diff(part['ends'])==0
        assert ref['empty']==empty.sum() and ref['remote']==len(position) and ref['queries']==part['work'].sum()
        recent = np.exp2(part['Recent'])
        copied = np.exp2(part['Copy'])
        expected = dict(Equal=(recent+copied)/2,WrongEqual=(recent+np.exp2(part['Wrong']))/2)
        for name,k,source in [('Relative','exact','Copy'),('Bounded','tree','Tree')]:
            d = (part['remote'][part[k]].astype('f8')-near.astype('f8'))/.07
            weight = np.where(empty,1.,1/(1+np.exp(-d)))
            np.testing.assert_allclose(part[name+'_weight'],weight)
            w = weight[:,None,None]
            expected[name] = (1-w)*recent+w*np.exp2(part[source])
            if name=='Relative':
                s = np.roll(w,192,axis=0)
                expected['Shift'] = s*copied+(1-s)*recent
                expected['Local'] = np.where(w>.5,copied,recent)
        for k,value in expected.items():
            np.testing.assert_allclose(part[k],np.log2(value),atol=1.e-6,rtol=1.e-6)
        table = {}
        for k in ref['wins']:
            a,b,c,d = part[k].reshape(-1,4).T
            table[k] = ((a>b)&(d>c)).astype(int)
            assert ref['wins'][k]==table[k].sum()
        for k,v in ref['change'].items():
            assert v==paired(table[k],table['Copy' if case.startswith('Lead') else 'WrongEqual'])
        cue = raw['cue']+(pad if case.startswith('Lead') else 0)
        for k,key in [('Copy','exact'),('Tree','tree'),('Wrong','wrong')]:
            assert ref['hits'][k]==(position[part[key]]//8==cue//8).sum()
        tables[case] = table
    def verdict(changes,m,ok=True):
        if not ok or any(x[0]<m for x in changes):
            return 'negative'
        return 'success' if all(x[1]>0 for x in changes) else 'inconclusive'
    for arm in ['Relative','Bounded']:
        for size in ['4096','16384']:
            def total(k):
                return tables['Lead'+size][k]+tables['Gap'+size][k]
            for ref in ('Equal','Shift'):
                assert results['combined'+size][arm][ref]==paired(total(arm),total(ref))
        safe = all(x[arm].sum()>=.9*x['Recent' if k.startswith('Lead') else 'Copy'].sum() for k,x in tables.items())
        assert results['decision'][arm]==dict(
            retain=verdict([results[k+'4096']['change'][arm] for k in ('Lead','Gap')],30,safe),
            value=verdict(list(results['combined4096'][arm].values()),15))
    cheap = all(results[k]['queries']<=results[k]['remote']/4 and
                tables[k]['Bounded'].sum()>=.9*tables[k]['Relative'].sum() for k in ('Lead16384','Gap16384'))
    assert results['decision']['cost']==('success' if cheap else 'negative')
    print('F452 checked all 1536 queries, rankings, mixtures, work, wins, contrasts and decisions.')


if __name__=='__main__':
    audit(*map(Path,[sys.argv[1],sys.argv[2],sys.argv[-6],sys.argv[-4]]))
