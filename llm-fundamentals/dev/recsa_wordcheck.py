"""F534. Revisit source documents and check the actual stored and queried views."""
from pathlib import Path
import re
import numpy as np
from tokenizers import Tokenizer
from story_corpus import BASE,canonical
from audit257 import load,digest
from subword_recheck import corpus_matches
import recsa_wordbank as bank
import recsa_wordpanel as data
from recsa_wordsearch import confirm
from recsa_mentions import separators

EQ = np.testing.assert_array_equal


def training(text,d,lex):
    a,b = d['pairs'].T
    assert len(a)==bank.TRAIN+bank.VALID
    assert min(a)-24>=135_000_000 and max(b[:bank.TRAIN])+1<265_000_000
    assert min(a[bank.TRAIN:])-24>=265_000_000 and max(b)+1<295_000_000
    assert ((b-a>=65)&(b-a<=225)).all()
    assert lex['train'][text[a]].all()
    EQ(text[a],text[b])
    assert lex['complete'][text[a+1]].all() and lex['complete'][text[b+1]].all()
    EQ(np.bincount(text[a[:bank.TRAIN]],minlength=10000),d['counts'])
    assert d['counts'].max()<=bank.TRAIN//10
    assert np.bincount(lex['types'][d['counts']>0],minlength=3).min()>=16
    for first in (135,265):
        limit = 265 if first==135 else 295
        for start in range(first*10**6,limit*10**6,10**7):
            indices = np.flatnonzero((a>=start)&(a<start+10**7))
            if not len(indices):
                continue
            edges = separators(text[start:start+10**7],lex)+start
            sid = np.searchsorted(edges,a[indices])
            EQ(sid,np.searchsorted(edges,b[indices]))
            assert len(np.unique(sid))==len(sid)
            for i,e in zip(indices,edges[sid-1]):
                prior = text[e+1:b[i]+1]
                valid = (prior[:-1]==text[a[i]])&lex['complete'][prior[1:]]
                assert valid.sum()==1 and valid.argmax()==a[i]-e-1
    key = text[a[:,None]+bank.OFFSET]
    q = text[b[:,None]+bank.QUERY]
    EQ(d['key'],np.where(lex['labels'][key],10000,key))
    EQ(d['query'],np.where(lex['labels'][q],10000,q))
    EQ(d['offset'],bank.bank(text,lex))
    assert not lex['held'][text[d['offset']]].any()
    assert max(d['offset'])+24<bank.FILL
    assert not np.isin(d['key'],lex['ids']).any() and not np.isin(d['query'],lex['ids']).any()


def documents(root,rows,panel,lex,text):
    x = panel['ids']
    assert x.shape==(768,16384) and panel['absent'].shape==(384,16384)
    assert x[:,-1].max()==0 and panel['absent'][:,-1].max()==0
    tok = Tokenizer.from_file(str(bank.path(root,257)/'tokenizer.json'))
    assert len(rows)==len(set(r['doc'] for r in rows))==768
    assert all(r['shard'] in data.SHARDS for r in rows)
    for group,sl in data.SL.items():
        ts = panel['target'][sl]
        each = len(ts)//48
        assert all(r['group']==group for r in rows[sl])
        EQ(np.repeat(ts[::each],each),ts)
        assert len(set(ts))==48 and np.all(lex['held'][ts]==(group!='Familiar'))
        EQ(panel['role'][sl],np.repeat(np.arange(3),len(ts)//3))
        EQ(lex['types'][ts],panel['role'][sl])
        if group in ('Transfer','Familiar'):
            for start in range(0,len(ts),4):
                assert sorted(r['lead'] for r in rows[sl][start:start+4])==[0,4096,8192,12288]
    for sl in (data.PILOT,data.SINGLETON):
        EQ(panel['target'][sl][::2],panel['target'][data.TRANSFER][::8])
    ends = data.endings(bank.path(root,257))
    for j in data.SHARDS:
        docs = load(BASE/f'data{j}.json')
        for i,r in enumerate(rows):
            if r['shard']!=j:
                continue
            t = docs[r['index']]['story'].strip()
            assert canonical(t).hex()==r['doc']
            w = r['word']
            enc = tok.encode(t,add_special_tokens=False)
            times = list(re.finditer(r'\b'+w+r'\b',t,flags=re.ASCII|re.I))
            slots = [r['y']] if r['first']<0 else [r['first'],r['y']]
            assert (len(times)==1)==(len(slots)==1)
            for at,m in zip(slots,times):
                assert m[0]==w and data.valid(t,m,w,r['role'])
                assert enc.offsets[at]==(m.start()-1,m.end())
                assert enc.ids[at]==panel['target'][i]==r['token']
            prior = np.array(enc.ids[:r['y']],dtype='<u2')
            k = bank.FILL+16384*i
            n = r['lead']
            prefix = 1023+n-len(prior)
            assert x[i,prefix-1]==2311
            EQ(x[i,:prefix-1],text[k:k+prefix-1])
            if r['first']<0:
                assert r['group']=='Singleton' and panel['cue'][i]==-1 and len(prior)>=32
                EQ(x[i,prefix:-1],prior)
            else:
                a,cut = r['first'],r['cut']
                assert 65<=len(prior)-a<=225 and a+25<=cut<=len(prior)-32
                assert ends[prior[cut-1]] and prefix+a==panel['cue'][i]
                p = prefix+cut
                width = 15360-n
                EQ(x[i,prefix:p],prior[:cut])
                EQ(x[i,p:p+width],text[k+p:k+p+width])
                EQ(x[i,p+width:-1],prior[cut:])
                if r['group']=='Transfer':
                    absent = panel['absent'][i-96]
                    EQ(absent[:p],text[k:k+p])
                    EQ(absent[p:],x[i,p:])
                    assert not np.array_equal(absent[:p],x[i,:p])
        del docs
    EQ(panel['absent'][:,-33:-1],x[data.TRANSFER,-33:-1])


def exposure(root,text,lex,d,panel):
    q = panel['ids'][:,-33:-1].copy()
    freq = np.array(load(bank.path(root,257)/'verified.json')['splits']['train']['frequencies'])
    assert not corpus_matches(text,{'q':q},freq)['q'].any()
    questions = set(map(bytes,bank.mask(q,lex)))
    assert len(questions)==768 and questions.isdisjoint(map(bytes,d['query']))
    a = panel['cue'][:672]
    key = panel['ids'][np.arange(672)[:,None],a[:,None]+bank.OFFSET]
    positive = set(map(bytes,bank.mask(key,lex)))
    assert positive.isdisjoint(map(bytes,d['key']))
    for start in range(0,len(d['offset']),16384):
        idx = d['offset'][start:start+16384,None]+bank.OFFSET
        assert positive.isdisjoint(map(bytes,bank.mask(text[idx],lex)))
    assert (d['counts'][panel['target'][data.FAMILIAR]]>0).all()
    assert (d['counts'][panel['target'][data.TRANSFER]]==0).all()
    confirm(panel['ids'],panel['cue'],lex)
    confirm(panel['absent'],np.full(384,-1),lex)


def check(out,root,lex,d,panel,text):
    training(text,d,lex)
    print('F534 training regions and words verified',flush=True)
    documents(root,load(out/'rows.json'),panel,lex,text)
    print('F534 re-encoded all 768 stories and checked removals',flush=True)
    exposure(root,text,lex,d,panel)
    print('F534 1152 hidden-target, mask and exposure checks passed',flush=True)
