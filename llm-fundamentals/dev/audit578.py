"""F578. Validate saved order, decision invariance, direct costs and timed ratios."""
from pathlib import Path
import sys
import numpy as np

import audit561
import audit578_search as search
from audit257 import digest,load
from audit524 import archive
from audit571 import validated
from audit571_search import keywords

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00566-recsa-pairstop.json'
eq = np.testing.assert_array_equal


def summarize(r,z):
    pooled = {}
    fields = 'sorted requests matches bounds probes pointers visits offered'.split()
    for k in search.NAMES:
        x = z[k].astype('i8')
        row = 3 if k in ('Compact','Both') else 4
        size = x[:,:,3]*4+x[:,:,4]*2+x[:,:,5]*4+x[:,:,6]*row
        pooled[k] = int(x[:,:,4].sum()),int(size.sum())
        for key,b,c in [('pooled',slice(None),slice(None)),('first',0,slice(None)),
                        ('second',1,slice(None)),('earlier',slice(None),slice(3072)),
                        ('later',slice(None),slice(3072,None))]:
            term = x[b,c].reshape(-1,8)
            current = r['work'][key][k]
            for field,values in zip(fields+['bytes'],[*term.T,size[b,c]],strict=True):
                assert current[field]==[int(values.sum()),int(values.max())]
    a,bytes1 = pooled['Original']
    b,bytes2 = pooled['Both']
    space = [sum(compact.values())/sum(original.values()) for original,compact in r['space']]
    assert space==r['size'] and b/a==r['probes'] and bytes2/bytes1==r['traffic']
    ok = 10*b<=7*a and bytes2<=bytes1 and max(space)<=.65
    assert r['decision']==('success' if ok else 'negative')


def clocks(r,t):
    assert t.shape==(2,8,4,2) and (t>0).all()
    for i,name in enumerate(search.NAMES):
        wall,cpu = t[:,:,i,0],t[:,:,i,1]
        expected = dict(milliseconds=np.median(wall)/1e6,thread=np.median(cpu)/1e6,
                        lo=wall.min()/1e6,hi=wall.max()/1e6,ratio=np.median(wall/t[:,:,0,0]),
                        relative=np.median(cpu/t[:,:,0,1]),share=np.median(cpu/wall),
                        share_min=np.min(cpu/wall))
        assert expected==r['time'][name]


def bank(paths,report,z,b,df,letters,size):
    records,q,t,_,_ = audit561.assemble(paths,b)
    reference = archive(paths[571],report,'search'+str(b))
    tags = [keywords(row,letters,df,8) for row in records]
    state,space = search.rows(tags)
    assert space==size
    weights = np.log(65537/(1+df.astype('f8')))
    check = []
    for i,question in enumerate(q):
        request = keywords(question,letters,df,16)
        cap = int(reference['Half_work'][i,2])//2
        check.append(search.check(state,request,cap,weights))
    eq([h for h,_ in check],z['visits'][b])
    for k in search.NAMES:
        eq([w[k] for _,w in check],z[k][b])
    eq(z['finalists'][b],reference['Half_ids'])
    eq(z['selected'][b],reference['Half_choice'])
    return int((z['selected'][b]==t[:,None]).any(1).sum())


def main(out,root):
    cfg,r = load(out/'setup.json'),load(out/'verified.json')
    assert cfg['spec_sha256']==digest(SPEC) and load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    assert r['setup']==digest(out/'setup.json') and r==load(out/'scores.json')
    assert digest(out/'timings.npz')==r['timings'] and digest(out/'lookup.npz')==r['raw']
    assert cfg['rotated']>0 and all(digest(HERE/k)==h for k,h in cfg['code'].items())
    old = root/'exp_00571/001_pairclue'
    assert cfg['archives']['571']==digest(old/'verified.json')
    paths,report,_ = validated(root,old)
    paths[571] = old
    src = np.load(root/'exp_00471/001_tags/records.npz')
    z = dict(np.load(out/'lookup.npz'))
    total = 0
    for b in (0,1):
        total += bank(paths,report,z,b,src['df'],src['letters'],r['space'][b])
        print('Verified pair matches, all search paths and outputs',b,flush=True)
    assert total==r['hits']==report['metrics']['pooled']['table']['Half']['two']
    clocks(r,np.load(out/'timings.npz')['ns'])
    summarize(r,z)
    print('Verified timings, probes, traffic and decision')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
