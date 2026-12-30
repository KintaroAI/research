"""F328. Freeze a new open passage set before measuring count-based neighborhoods."""
import json
from pathlib import Path
import sys
import numpy as np
from tokenizers import Tokenizer
from audit257 import digest,load
from subword_holdout import write
import subword_filtered as filt
import subword_countwords as ref
import fresh_gallery as fg

HERE=Path(__file__).resolve().parent
SPEC=HERE.parent/'tasks/00316-subword-fresh.json'
FILES=('subword_fresh','fresh_gallery','test_subword_fresh','audit328','subword_categories',
       'subword_countwords','subword_filtered','breadth_probe','subword_holdout','story_corpus','audit257','audit309')


def paths(root):
    return {i:root/f'exp_{i:05d}'/('001_'+nm) for i,nm in [
        (235,'deep'),(257,'corpus'),(281,'matched'),(299,'adjacent'),(315,'countwords')]}


def inputs(s,p):
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    code={k:digest(HERE/(k+'.py')) for k in FILES}
    assert digest(p[235]/'setup.json')=='3727a9dcb085cbc6818e6dc68aa095662561b1d33ee31c476b18485125a1834f'
    f=load(p[235]/'setup.json')['selection']
    h={**f['shards'],**f['excluded']}
    cfg=dict(spec_sha256=digest(SPEC),code=code,prior=[],numpy=np.__version__,seed=s.SEED,
             shards={k:h[k] for k in fg.SHARDS},excluded={k:h[k] for k in [f'data{i:02d}.json' for i in (*range(33),49)]})
    r,m={},{}
    for i in (257,281,299,315):
        r[i],m[i]=load(p[i]/'verified.json'),load(p[i]/'setup.json')
        assert r[i]==load(p[i]/'scores.json') and digest(p[i]/'setup.json')==r[i]['setup']
        cfg['f'+str(i)]=digest(p[i]/'verified.json')
        if i in s.PRIOR:assert cfg['f'+str(i)]==s.PRIOR[i]
    assert m[315]['code']['subword_countwords']==code['subword_countwords']
    assert m[315]['f257']==cfg['f257'] and m[315]['f299']==cfg['f299']
    for name,fp in m[257]['artifacts'].items():assert digest(p[257]/name)==fp
    for k in ('train','validation'):assert digest(p[257]/(k+'.bin'))==r[257]['splits'][k]['sha']
    assert digest(p[281]/'pairs.npz')==r[281]['raw']
    assert digest(p[299]/'offsets.npz')==r[299]['raw']['offsets']
    assert m[257]['library']==digest(Path(s.tokenizers.tokenizers.__file__))
    tok=Tokenizer.from_file(str(p[257]/'tokenizer.json'))
    pieces=[bytes.fromhex(x) for x in load(p[257]/'pieces.json')]
    starts,rows=ref.draw(np.memmap(p[257]/'train.bin',mode='r',dtype='<u2'))
    with np.load(p[299]/'offsets.npz') as z:np.testing.assert_array_equal(starts,z['starts'],strict=True)
    assert ref.stamp(rows)==m[315]['stream'] and rows.shape==(1024,256,80)
    val=np.fromfile(p[257]/'validation.bin',dtype='<u2')
    val=val[np.arange(256)[:,None]*384+np.arange(64)].reshape(1024,16)
    assert ref.stamp(val)==m[315]['validation']
    return cfg,tok,pieces,rows,val


def collect(s,cfg,tok,pieces,markers):
    banned=s.holdout.exclude(cfg)
    ids=dict(zip(markers.ravel().tolist(),s.WORDS,strict=True))
    pools={(w,p):[] for w in s.WORDS for p in s.POS}
    for name in fg.SHARDS:
        assert digest(s.BASE/name)==cfg['shards'][name]
        stories=json.loads((s.BASE/name).read_bytes())
        for j in range(0,len(stories),512):
            todo=[]
            for i,story in enumerate(stories[j:j+512],j):
                text=story['story'].strip()
                if not s.POSSIBLE.search(text):continue
                key=s.canonical(text)
                if key not in banned:
                    todo.append((text,key.hex(),i))
                    banned.add(key)
            if not todo:continue
            for enc,(text,doc,i) in zip(tok.encode_batch([x[0] for x in todo]),todo,strict=True):
                for r in s.windows(text,enc,ids,pieces,tok,doc,int(name[4:6]),i):
                    pools[r.word,r.pos].append(r)
        del stories
        print(name,sum(map(len,pools.values())),min((len(v),k) for k,v in pools.items()))
    return pools


def prepare(s,cfg,tok,pieces,p):
    markers,neutral=s.vocabulary(tok,pieces)
    pools=collect(s,cfg,tok,pieces,markers)
    words,pos=s.schedule()
    banned=set()
    passes=[]
    for _ in range(9):
        kept,n=filt.purge(pools,banned)
        rows,info=s.select(kept,words,pos,neutral)
        fields=s.pack(rows,words,pos,markers,neutral,tok,pieces)
        training=s.check_training(fields,p[257],p[281])
        hits=filt.hit_rows(fields['ids'],training)
        passes.append(dict(removed=sum(n),hits=hits,training=training,info=info))
        if not hits:return fields,passes
        banned.update(tuple(r['ids']) for r in hits)
    raise ValueError('Literal matches after eight replacements')


def trigrams(ids,pieces):
    keys=[]
    for row in ids.reshape(-1,16):
        t=b''.join(pieces[i] for i in row).decode().casefold()
        keys.append({t[j:j+3] for j in range(len(t)-2)})
    index={k:i for i,k in enumerate(sorted(set.union(*keys)))}
    hot=np.zeros((1536,len(index)),np.float32)
    for i,ks in enumerate(keys):hot[i,[index[k] for k in ks]]=1
    hot=hot.reshape(2,768,-1)
    a=(hot@hot.swapaxes(-1,-2)).astype('f8')
    n=hot.sum(-1,keepdims=True)
    return a/(n+n.swapaxes(-1,-2)-a)


def measure(out,p,fields,pieces,rows,val,verify):
    ids=fg.clean_and_neutral(fields)
    _,weights=ref.idf(rows)
    matched=load(p[315]/'verified.json')['statistics']
    views,raw={},{}
    for k in ('Trigram','CountsRotate','Counts'):
        if k=='Trigram':
            sim=trigrams(ids,pieces)
        else:
            counts=ref.count(*ref.parts(rows,k=='CountsRotate'))
            assert ref.stamp(counts)==matched[k]['counts']
            table,_=ref.positive(counts)
            del counts
            sim=fg.cosine(ref.pool(ids,table,weights),ref.pool(val,table,weights).mean(0))
            del table
        views[k],trace=fg.scores(sim,fields)
        ref.store(out,k,dict(matrix=sim,trace=trace),verify)
        raw[k]=digest(out/(k+'.npz'))
        print(k,[(q['local']['estimate'],q['precision']) for q in views[k].values()])
    return dict(setup=digest(out/'setup.json'),raw=raw,views=views,**fg.judge(views))


def main(mode,out,root):
    assert mode in ('preflight','run','verify')
    out.mkdir(exist_ok=True,parents=True)
    s=fg.sampler()
    p=paths(root)
    cfg,tok,pieces,rows,val=inputs(s,p)
    panel=out/'panel.npz'
    if mode!='run':
        fields,history=prepare(s,cfg,tok,pieces,p)
        fil=mode=='verify'
        filt.store_panel(panel,fields,fil)
        filt.store_bytes(out/'review.txt',s.review(fields).replace('F309','F328').encode(),fil)
    else:
        fields=filt.read_panel(panel)
        history=load(out/'setup.json')['history']
    fg.controls(fields)
    training=history[-1]['training']
    assert not any(v['hits'] for v in training.values())
    n=sum(v['starts'] for v in training.values())
    groups=dict(documents=768,training=n,pairs=262144,ideal=768,null=768,edits=768,labels=32)
    cfg.update(panel=digest(panel),review=digest(out/'review.txt'),history=history,
               observations=[dict(group=k,metric='errors',value=0,count=v) for k,v in groups.items()])
    if mode=='preflight':return write(out/'setup.json',cfg)
    assert cfg==load(out/'setup.json')
    res=measure(out,p,fields,pieces,rows,val,mode=='verify')
    print(res['decision'],res['checks'])
    if mode=='run':return write(out/'scores.json',res)
    assert res==load(out/'scores.json')
    write(out/'verified.json',res)


if __name__=='__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))
