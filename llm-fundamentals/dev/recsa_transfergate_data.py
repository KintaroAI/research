"""F584. A fresh stream, the 11 frozen schedules and exact text overlap diagnostics."""
import numpy as np
from tokenizers import Tokenizer
from story_corpus import BASE,canonical
from subword_common import digest,load
from subword_recheck import corpus_matches
from recsa_permute_data import H,WIDTH,eq,NAMES as BASELINES,TRIPLE,predict as original
from recsa_changeprice_model import deploy,RULES
from recsa_changeprice_score import forecast

NAMES=(*BASELINES,*RULES)
START=65536
COUNT=2304


def inputs(root,out,cfg,pilot):
    path=root/'exp_00582/001_changeprice'
    info=load(path/'verified.json')
    assert info==load(path/'scores.json') and info['setup']==digest(path/'setup.json')
    assert info['files']['fit']==digest(path/'fit.npz')
    cfg.update(f582=digest(path/'verified.json'),fit=info['files']['fit'])
    rule=dict(np.load(path/'fit.npz'))
    limits=info['budget']['threshold']
    eq(rule.pop('cuts'),[limits[k] for k in RULES])
    src=root/'exp_00257/001_corpus'
    assert digest(src/'setup.json')==load(src/'verified.json')['setup']
    cfg['tokenizer']=digest(src/'tokenizer.json')
    assert cfg['tokenizer']==load(src/'setup.json')['artifacts']['tokenizer.json']
    shard=BASE/'data44.json'
    cfg['shard']=digest(shard)
    assert cfg['shard']=='f67d5f7cc449ac30d97976ac9d95cd481904aad1941c346afb32349ce559f95c'
    file=out/'stream.bin'
    if pilot:
        seen={}
        for row in load(shard):
            s=row['story'].strip()
            if s:
                seen.setdefault(canonical(s),s)
            if len(seen)==9000:
                break
        assert len(seen)==9000
        tok=Tokenizer.from_file(str(src/'tokenizer.json'))
        assert tok.encode('\n\n',add_special_tokens=False).ids==[2311]
        ids=tok.encode_batch(list(seen.values()),add_special_tokens=False)
        np.concatenate([np.asarray(r.ids+[2311],dtype='<u2') for r in ids])[:-1].tofile(file)
    text=np.fromfile(file,dtype='<u2')
    cfg['stream']=digest(file)
    assert START+COUNT*512<=len(text) and text.max()<10000
    return text,(rule,limits)


def duplicates(root,panel,text,phase):
    center=START+512*np.arange(len(phase))+phase
    q={k:text[center[:,None]+j+np.arange(128)] for k,j in [('source',-128),('return',0)]}
    src=root/'exp_00257/001_corpus'
    hits={}
    for split in ('train','report'):
        path=src/(split+'.bin')
        assert digest(path)==load(src/'verified.json')['splits'][split]['sha']
        data=np.memmap(path,mode='r',dtype='<u2')
        freq=np.bincount(data[:1000000],minlength=10000)
        hits[split]={k:int(v.sum()) for k,v in corpus_matches(data,q,freq).items()}
    endings=set(map(bytes,np.asarray(panel['target'],dtype='<u2')))
    hits['endings']={k:sum(bytes(row) in endings for row in rows) for k,rows in q.items()}
    return hits


def predict(lib,r,x,model):
    out=original(lib,r,x)
    selected,_=deploy(r,*model)
    inputs=r|out
    for k,v in selected.items():
        cost=forecast(lib,inputs,k,v)
        assert (cost-out['Anchor']).cumsum(1).max()<=-np.log2(.95)+1.e-8
        out.update({k:cost,k+'Calls':v})
    return out


def blocks(text,pilot=False):
    if pilot:
        first=START-32*512
        phase=12*np.arange(32)
    else:
        first=START
        rng=np.random.default_rng(5841)
        phase=np.concatenate([rng.permutation(384) for _ in range(6)])
        eq(np.bincount(phase),6)
    n=len(phase)
    center=first+512*np.arange(n)
    x=text[center[:,None]+np.arange(-H,512)]
    row=np.arange(n)[:,None]
    start=H+phase-WIDTH
    assert start.min()>0 and start.max()+128<=15744
    sections=start[:,None]+np.arange(WIDTH)
    segment=x[row,sections]
    swap=x.copy()
    swap[row,sections]=np.roll(segment,128,axis=1)
    blank=swap.copy()
    blank[row,sections[:,:128]]=text[center[:,None]-H+np.arange(-128,0)]
    eq(swap[row,sections[:,:128]],x[row,H+phase[:,None]+np.arange(-128,0)])
    eq(blank[:,-1024:],swap[:,-1024:])
    eq(swap[row,H+phase[:,None]+np.arange(128)],x[row,H+phase[:,None]+np.arange(128)])
    assert np.all(np.any(swap[row,sections[:,:128]]!=blank[row,sections[:,:128]],axis=1))
    assert np.all(np.diff(center+phase)>=128)
    return dict(Interrupted=swap,Removed=blank,Intact=x),phase
