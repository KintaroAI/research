"""F00040. Disjoint 128-target excerpts unused by the F00033 training lineage."""
import numpy as np
import matched_text as mt

WIDTH=129
ROWS=1024
TEST=256
CHECK={
    'S':'9fc3f836edd5bb88903fd456015d808ea5bf7dffd879e25c9dbf51be97f700f0',
    'G':'5a3ddf32cb10920b55f6c57a313d2783e38bfef03899705941e59a50b21559d7',
    'end-S':'71764302f2a4fba08f26e1640a8b0fd78590831e5e659909f47f09094e372a89',
    'end-G':'3279bdad539741c977172f2f3baf9a0cad34a5dc4f254b1a78fba4d3af02489b'
}


def verify(key, raw, others):
    if mt.matches(raw,others):
        raise ValueError(f'Cross-split repeat in {key}')
    windows = len(raw)-127
    if len({raw[i:i+128] for i in range(windows)})!=windows:
        raise ValueError(f'Internal repeat in {key}')


def corpus():
    train,probe,meta=mt.corpora()
    raw=mt.read('S')
    rest=mt.normalize(raw[:9*len(raw)//10].decode())[mt.TRAIN:]
    new=dict(S=rest[:WIDTH*ROWS],G=mt.stories('data03',5000)['G'][:WIDTH*ROWS])
    new.update({'end-S':rest[WIDTH*1040:WIDTH*1296],
                'end-G':mt.stories('data03',10000)['G'][:WIDTH*TEST]})
    seen={f'{name}-{k}':v for name,data in [('train',train),('probe',probe)] for k,v in data.items()}
    for k,text in new.items():
        assert mt.digest(text)==CHECK[k]
        assert len(text)==WIDTH*(TEST if '-' in k else ROWS)
        verify(k,text,seen)
        seen[k]=text
    rows={k:np.frombuffer(v,np.uint8).reshape(-1,WIDTH) for k,v in new.items()}
    data={}
    for i,k in enumerate('SG'):
        data[k]=rows[k][np.random.default_rng(2740+i).permutation(ROWS)]
    old={k:np.lib.stride_tricks.sliding_window_view(np.frombuffer(probe[k],np.uint8),WIDTH)[::128]
         for k in 'SG'}
    tests={'old-'+k:v.copy() for k,v in old.items()}
    tests.update({k:v.copy() for k,v in rows.items() if '-' in k})
    return data,tests,dict(base=meta,raw=CHECK,shuffled={k:mt.digest(v.tobytes()) for k,v in data.items()})


def visits(key,span=64):
    assert 0<span<=ROWS and ROWS%span==0 and key in ('SG','GS')
    return (key[0]*span+key[1]*span)*(ROWS//span)


def even_tape():
    return np.random.default_rng(2742).permutation(np.repeat([0,1],ROWS))
