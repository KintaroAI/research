"""F330. Evaluate frozen F326 symbols on independently sampled nouns."""
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from audit257 import digest,load
from subword_holdout import write
from subword_countwords import store,stamp
import lexicon_eval as key
import referent_probe as probe
import subword_filtered as filt

HERE=Path(__file__).resolve().parent
SPEC=HERE.parent/'tasks/00318-subword-referent.json'
FILES=('audit257','audit309','story_corpus','subword_holdout','subword_categories','subword_filtered',
       'subword_countwords','breadth_probe','lexicon_eval','lexicon_model','subword_referent',
       'referent_probe','test_subword_referent','audit330')
RECORDS={
    257:'3b37f8b44f39fb6dbdca7bf8cd12cef60cc5f3bc0d63ba89aa79bff6596d971b',
    281:'e0409a96922a7f3901469ff22606c53c86776405744d5d602703b42876cd9316',
    313:'620fc9ef11d10677dce731a84580920924bd793738cfe0b9efaae11a2a33d508',
    326:'b10f9ef1aba102bc2962079608e22b6e2bd441e5ad76432911b66a6a086a5185'}
SOURCE='3727a9dcb085cbc6818e6dc68aa095662561b1d33ee31c476b18485125a1834f'


def paths(root):
    return {n:root/f'exp_{n:05d}'/('001_'+name) for n,name in (
        (235,'deep'),(257,'corpus'),(281,'matched'),(313,'filtered'),(326,'lexicon'))}


def inputs(s,p):
    import torch
    import lexicon_model as model
    model.setup()
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    code={k:digest(HERE/(k+'.py')) for k in FILES}
    assert digest(p[235]/'setup.json')==SOURCE
    prior=load(p[235]/'setup.json')['selection']
    hashes={**prior['shards'],**prior['excluded']}
    assert set(hashes)=={f'data{i:02d}.json' for i in range(50)}
    cfg=dict(spec_sha256=digest(SPEC),code=code,f235=SOURCE,seed=s.SEED,prior=[],numpy=np.__version__,
             torch=str(torch.__version__),threads=torch.get_num_threads(),words=list(s.WORDS),
             familiar=list(filt.source.WORDS),shards={k:hashes[k] for k in probe.SHARDS},
             excluded={k:v for k,v in hashes.items() if k not in probe.SHARDS})
    data,meta={},{}
    for n,h in RECORDS.items():
        assert digest(p[n]/'verified.json')==h
        cfg['f'+str(n)]=h
        data[n],meta[n]=load(p[n]/'verified.json'),load(p[n]/'setup.json')
        assert data[n]==load(p[n]/'scores.json') and data[n]['setup']==digest(p[n]/'setup.json')
        for k,fp in code.items():
            if k in meta[n]['code']:
                assert meta[n]['code'][k]==fp
    assert data[326]['decision']==data[313]['decision']=='success'
    assert meta[326]['f313']==cfg['f313'] and meta[326]['f257']==cfg['f257']
    assert meta[257]['library']==digest(Path(s.tokenizers.tokenizers.__file__))
    for name,fp in meta[257]['artifacts'].items():
        assert digest(p[257]/name)==fp
    assert digest(p[257]/'train.bin')==data[257]['splits']['train']['sha']
    assert digest(p[281]/'pairs.npz')==data[281]['raw']
    assert digest(p[313]/'panel.npz')==data[313]['raw']
    tok=Tokenizer.from_file(str(p[257]/'tokenizer.json'))
    pieces=[bytes.fromhex(x) for x in load(p[257]/'pieces.json')]
    old=filt.read_panel(p[313]/'panel.npz')
    markers,neutral=filt.source.vocabulary(tok,pieces)
    assert np.array_equal(old['markers'],markers) and old['neutral']==neutral
    chosen,models={},{}
    for name in model.ARMS:
        for k in (name,name+'-weights'):
            assert digest(p[326]/(k+'.npz'))==data[326]['raw'][k]
        with np.load(p[326]/(name+'-weights.npz')) as params:
            encoder=model.Code(params['idf'])
            encoder.load_state_dict({k:torch.from_numpy(a) for k,a in params.items()})
        with np.load(p[326]/(name+'.npz')) as z:
            packet=z['wire16'][0]
        np.testing.assert_array_equal(key.write_scores(encoder.emit(old['ids'])),packet,strict=True)
        selected=probe.choose(key.binary(key.read(packet)).reshape(768,512))
        chosen[name]=selected.tolist()
        models[name]=encoder.eval().requires_grad_(False)
    cfg.update(selected=chosen)
    return cfg,tok,pieces,models,markers


def collect(s,cfg,tok,pieces,markers):
    banned=s.holdout.exclude(cfg)
    ids=dict(zip(markers.ravel().tolist(),s.WORDS,strict=True))
    pools={(w,p):[] for w in s.WORDS for p in s.POS}
    for name in probe.SHARDS:
        assert digest(s.BASE/name)==cfg['shards'][name]
        stories=load(s.BASE/name)
        for j in range(0,len(stories),512):
            todo=[]
            for i,story in enumerate(stories[j:j+512],j):
                text=story['story'].strip()
                if not s.POSSIBLE.search(text):
                    continue
                identity=s.canonical(text)
                if identity not in banned:
                    todo.append((text,identity.hex(),i))
                    banned.add(identity)
            if not todo:
                continue
            for enc,(text,doc,i) in zip(tok.encode_batch([x[0] for x in todo]),todo,strict=True):
                for row in s.windows(text,enc,ids,pieces,tok,doc,int(name[4:6]),i):
                    pools[row.word,row.pos].append(row)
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
        print('Round',len(passes),'exact matches',len(hits))
        if not hits:
            return fields,passes
        banned.update(tuple(r['ids']) for r in hits)
    raise ValueError('Literal matches after eight replacements')


def qualify(s,tok,pieces,fields,old,history):
    import test_subword_referent as tests
    ids=probe.edits(fields,old)
    words,pos=s.schedule()
    assert np.array_equal(words,fields['word']) and np.array_equal(pos,fields['pos'])
    assert len(set(fields['doc'].flat))==len(set(fields['text'].flat))==768
    assert set(fields['shard'].flat)<={46,47,48}
    markers,neutral=s.vocabulary(tok,pieces)
    assert np.array_equal(markers,fields['markers']) and neutral==fields['neutral']
    for layer in ids[1:]:
        strings=[b''.join(pieces[i] for i in row).decode('ascii') for row in layer]
        assert len(set(strings))==768
        assert [enc.ids for enc in tok.encode_batch(strings)]==layer.tolist()
    observed=tests.oracle(ids,fields,old)
    scans=history[-1]['training']
    assert not history[-1]['hits'] and not any(v['hits'] for v in scans.values())
    observed.update(archives=5,sources=768,train=sum(v['starts'] for v in scans.values()),
                    support=2304,markers=64,edits=65*768,rules=tests.rules())
    requirements=load(SPEC)
    items=requirements['input']+requirements['measurement']+requirements['control']
    assert {v['group'] for v in items}==set(observed)
    for item in items:
        assert item['metric']=='errors' and item['limit']==0 and item['op']=='=='
        assert observed[item['group']]>=item['min_count']
    return ids,[dict(group=k,metric='errors',count=v,value=0) for k,v in observed.items()]


def evaluate(out,models,selected,ids,verify):
    views,raw={},{}
    for name,encoder in models.items():
        # Store extra FP32 evidence only for rows with nearly equal scores at the cutoff.
        wire=[]
        boundary=[]
        for j,batch in enumerate(ids):
            scores=encoder.emit(batch)
            wires=key.write_scores(scores)
            wire.append(wires)
            top=np.sort(scores,axis=-1)[:,-17:]
            near=(top[:,1]-top[:,0])<.00004
            boundary.append((np.flatnonzero(near)+j*768,scores[near]))
        wire=np.array(wire)
        rows=np.concatenate([b[0] for b in boundary])
        exceptions=np.concatenate([b[1] for b in boundary])
        data=dict(wire=wire,rows=rows,exceptions=exceptions)
        raw[name],_=store(out,name,data,verify)
        binary=key.binary(key.read(wire))
        r=views[name]=probe.measure(binary,np.array(selected[name]))
        print(name,'near ties',len(rows),'natural',r['classification']['natural']['estimate'],
              'fresh',r['classification']['fresh']['estimate'],
              'retrieval',{k:v['estimate'] for k,v in r['retrieval'].items()})
    return dict(setup=digest(out/'setup.json'),views=views,raw=raw,**probe.decide(views))


def main(mode,out,root):
    assert mode in ('preflight','run','verify')
    out.mkdir(exist_ok=True,parents=True)
    s=probe.sampler()
    p=paths(root)
    cfg,tok,pieces,models,old=inputs(s,p)
    panel=out/'panel.npz'
    if mode!='run':
        fields,history=prepare(s,cfg,tok,pieces,p)
        filt.store_panel(panel,fields,mode=='verify')
        filt.store_bytes(out/'review.txt',s.review(fields).replace('F309','F330').encode(),mode=='verify')
    else:
        fields=filt.read_panel(panel)
        history=load(out/'setup.json')['history']
    ids,controls=qualify(s,tok,pieces,fields,old,history)
    cfg.update(panel=digest(panel),review=digest(out/'review.txt'),history=history,
               edits=stamp(ids),observations=controls)
    if mode=='preflight':
        print('Qualified',controls)
        return write(out/'setup.json',cfg)
    assert cfg==load(out/'setup.json')
    result=evaluate(out,models,cfg['selected'],ids,mode=='verify')
    print(result['decision'],result['transfer'],result['use'],result['balanced'])
    if mode=='run':
        return write(out/'scores.json',result)
    assert result==load(out/'scores.json')
    write(out/'verified.json',result)


if __name__=='__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))
