"""F488. Exact 64-ID records and unchanged F479 and F481 slot lists."""
from pathlib import Path

import numpy as np

from audit257 import digest,load
from posting_budget import tag
from silence_rule import calibrate

HERE = Path(__file__).resolve().parent
SIZES = (1024,65536,524288)
N = 1536
METHODS = ('Full','Rescore32','Pair')
POLICIES = ('Soft','Selective')
PINS = {
    257:('corpus','3b37f8b44f39fb6dbdca7bf8cd12cef60cc5f3bc0d63ba89aa79bff6596d971b'),
    258:('dense','01a94285bab0d4ca75a999bf79d4ecc4a68f366086064fe7dd3fef2bf58b2fa4'),
    457:('reindex','2087b22a7e0231ad92aa9e639fa0d8dc7bec8065338241a1966c5d644c2879cd'),
    471:('tags','603450843fe9d1ce1fde00140fb8107af046e489cdd61e8248e26c45aa795c62'),
    479:('budgetpost','5a6740c66bd2ad42f0088ce478abd9cba81e29fac0798b6310720ff9e69227a5'),
    481:('pairpost','7518859d8243262855309d2e2fb3410121ef1545aae4802bc06de9ae6712b739'),
    483:('silence','f5941aec228e26e2c02570e74a02b8ccd1991d93271ba50e4d1b55809cf87ef4'),
}
eq = np.testing.assert_array_equal


def inputs(root):
    paths,proof = {},{}
    for i,(suffix,pin) in PINS.items():
        p = paths[i] = root/f'exp_{i:05d}'/('001_'+suffix)
        assert digest(p/'verified.json')==digest(p/'scores.json')==pin
        report = load(p/'verified.json')
        assert digest(p/'setup.json')==(report['training']['setup'] if i==258 else report['setup'])
        proof[i] = load(p/'setup.json')
        if i==257:
            assert digest(p/'train.bin')==report['splits']['train']['sha']
        elif i==258:
            assert digest(p/'terminal.pt')==report['training']['weights']
        elif i==481:
            for key,h in report['raw'].items():
                assert digest(p/(key+'.npz'))==h
        else:
            assert digest(p/'records.npz')==report['raw']
        if i in (471,479,481,483):
            assert all(digest(HERE/(k+'.py'))==h for k,h in proof[i]['code'].items())
    with np.load(paths[471]/'records.npz') as src:
        packet = {k:src[k] for k in ('text','Recent','source','loc','letters','df','Rare8Tags',
                                     'PresentRare8','MissingRare8')}
        cut = calibrate(src['BookendsMissingRare8Gap'])
    assert cut==proof[483]['cut'] and proof[483]['old']==proof[471]['cutoff']
    eq(packet['text'][:,:64],packet['source'][packet['loc']],strict=True)
    eq(packet['loc']//1024,np.arange(N)//768)
    assert len(set(map(bytes,packet['source'])))==2048
    assert len(set(map(bytes,packet['text'][:,64:96])))==N
    with np.load(paths[479]/'records.npz') as old:
        eq(old['query'],packet['text'][:,64:96],strict=True)
        eq(old['loc'],packet['loc'])
    return paths,packet,proof[471],dict(old=proof[483]['old'],cut=cut)


def pools(paths,data):
    train = np.memmap(paths[257]/'train.bin',mode='r',dtype='<u2')
    full = train[300000000:300000000+(len(train)-300000000)//64*64].reshape(-1,64)
    blocks = []
    with np.load(paths[479]/'records.npz') as old:
        for b in (0,1):
            offsets = old[f'start{b}'].astype('i8')-300000000
            assert (offsets%64==0).all() and offsets.min()>=0
            text = np.vstack((data['source'][1024*b:1024*(b+1)],full[offsets//64]))
            assert text.shape==(524288,64)
            blocks.append(text)
    return blocks


def banks(paths,data,blocks,qualify):
    tables = {}
    with np.load(paths[479]/'records.npz') as prior:
        for b,full in enumerate(blocks):
            if qualify:
                computed = tag(full,data['df'],data['letters'])
                eq(computed[:1024],data['Rare8Tags'][1024*b:1024*(b+1)])
            for n in SIZES:
                head = f'n{n}b{b}'
                order = prior[head+'Order']
                eq(np.sort(order),np.arange(n))
                if qualify:
                    eq(computed[order],prior[head+'Tags'],strict=True)
                support = data['loc']//1024==b
                y = np.where(support,np.argsort(order)[data['loc']%1024],-1)
                assert support.sum()==768
                eq(full[order[y[support]]],data['text'][support,:64],strict=True)
                tables[n,b] = row = dict(truth=y)
                with np.load(paths[481]/(head+'-rank.npz')) as new:
                    eq(y,new['truth'])
                    for k in METHODS:
                        ranks = new[k+'Top']
                        assert ranks.shape==(N,8) and ranks.max()<n
                        assert (np.diff(np.sort(ranks.astype('i8'),axis=1))>0).all()
                        if k!='Pair':
                            eq(ranks,prior[f'n{n}'+k+'Top'][b*N:b*N+N],strict=True)
                        row[k+'IDs'] = order[ranks]
                        row[k+'Rank'] = ranks
                        row[k+'Work'] = new[k+'Work']
                if n==1024:
                    a = np.where(support[:,None],data['PresentRare8'],data['MissingRare8'])
                    eq(a,row['FullIDs']+1024*b)
                    eq(row['FullIDs'],row['Rescore32IDs'])
    return tables


def duplicates(blocks,target):
    """Post-hoc scan of exact 32-ID answers within individual training records."""
    wanted = set(map(bytes,target))
    result = {}
    for b,full in enumerate(blocks):
        hits = set()
        start = 1024
        for n in SIZES:
            for record in full[start:n]:
                row = bytes(record)
                for j in range(0,66,2):
                    if row[j:j+64] in wanted:
                        hits.add(row[j:j+64])
            result[f'n{n}b{b}'] = np.array([bytes(row) in hits for row in target])
            start = n
    return result
