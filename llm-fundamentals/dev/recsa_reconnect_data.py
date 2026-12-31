"""F554. Reuse the authorized F543 triplets and only the first address per block."""
import numpy as np
from subword_common import digest,load

BANK=15744
END=16385
COUNT=128
B=32
WIDTH=128
STARTS=BANK-WIDTH+1
VIEWS=('Interrupted','Removed','Intact')
START=END-COUNT+np.arange(0,COUNT,B)
eq=np.testing.assert_array_equal


def sources(root):
    path=root/'exp_00543/001_continuous'
    model=root/'exp_00435/001_length'
    cfg=load(path/'setup.json')
    report=load(path/'verified.json')
    assert report==load(path/'scores.json') and digest(path/'setup.json')==report['setup']
    assert cfg['source']==digest(path/'source.json') and digest(model/'verified.json')==cfg['f435']
    saved=load(model/'verified.json')
    assert saved==load(model/'scores.json') and digest(model/'setup.json')==saved['setup']
    checkpoint=model/'DenseLong-16384.pt'
    assert digest(checkpoint)==saved['DenseLong']['states'][-1]
    source=load(path/'source.json')
    assert digest(path/'panel.npz')==source['panel'] and digest(path/'rows.json')==source['rows']
    rows=load(path/'rows.json')
    assert len(rows)==2176 and len({r['doc'] for r in rows})==2176
    panel=dict(np.load(path/'panel.npz'))
    assert len(set(map(bytes,panel['target'])))==2176
    for tag in VIEWS:
        eq(panel[tag][:,-COUNT-B:],panel['Intact'][:,-COUNT-B:])
        eq(panel[tag][:,-COUNT:],panel['target'])
    truth=panel['source']
    for i,entry in enumerate(rows):
        a,b=truth[i]
        assert a==entry['first'] and b-a==entry['cut'] and 0<a<b<BANK
        eq(panel['Interrupted'][i,a:b],panel['Intact'][i,END-entry['length']:END-entry['length']+b-a])
    references={}
    for tag in VIEWS:
        name=tag+'-scores.npz'
        assert digest(path/name)==report['files'][name]
        with np.load(path/name) as f:
            selected=f['at'][:,1,::B]
            assert selected.shape==(2048,4) and selected.min()>=0 and selected.max()<BANK
            references[tag]=dict(address=selected.astype('i4'),work=f['work'][:,::B],
                                 Age4=f['loss'][:,0],Protected=f['loss'][:,4])
    eq(references['Removed']['address'],references['Intact']['address'])
    return checkpoint,panel,references,dict(f435=cfg['f435'],f543=digest(path/'verified.json'),
                                             panel=source['panel'],reader=digest(checkpoint))


def displaced(index):
    return (index+STARTS//2)%STARTS


def plan(address,end=None):
    rows=address.shape[0]
    recent=np.tile(START,(rows,1))
    first=np.clip((address.astype('i8')//8)*8-60,0,STARTS-1)
    prompts={f'Local{n}':[(recent-n,n)] for n in (32,96,512)}
    last=(recent-B,B)
    prompts.update(Adjacent=[(recent-B-WIDTH,WIDTH),last],
                   Tree=[(first,WIDTH),last],Far=[(displaced(first),WIDTH),last])
    if end is not None:
        left=np.broadcast_to(np.clip(end[:,None]-WIDTH,0,STARTS-1),first.shape)
        prompts['Supplied']=[(left,WIDTH),last]
    return prompts


def inputs(x,parts):
    t=[x[np.arange(len(x))[:,None,None],left[:,:,None]+np.arange(width)] for left,width in parts]
    y=x[:,-COUNT:].reshape(len(x),4,B)
    return np.concatenate(t+[y],axis=2).reshape(len(x)*4,-1)
