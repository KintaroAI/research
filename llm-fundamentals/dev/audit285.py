"""F285. Independent CPU checks using physical row order and raw packet bytes."""
from collections import Counter
from pathlib import Path
import re
import sys

import numpy as np
from tokenizers import Tokenizer

from audit257 import digest,load

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00273-subword-handoff.json'
FITS = ('Next','Synopsis','Shift')
METHODS = ('F258','F263',*[k+a for k in ('F283','F284','Root') for a in FITS])
EXTRA = ('Trigram','Word','ID','First','Verb','Oracle','Flipped')
VIEWS = dict(main='qp',event='qe',repeat='rp',repeat_event='re')
ACTORS = 'Tim Tom Ben Sam Max Bob Joe Alex Jack Dan Rob Jim Fred Leo Adam Ted'.split()
PAIRS = ('rabbit bunny rock stone bicycle bike picture photo hat cap cup mug bag sack dish plate '
         'dog puppy cat kitten flower rose bird parrot toy doll fruit banana coin penny insect beetle '
         'instrument flute tool hammer animal mouse snack cookie gem diamond plant cactus vegetable carrot '
         'container box').split()


def close(actual,expected):
    np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-12)


def bindings(out,paths):
    rec,meta = load(out/'verified.json'),load(out/'setup.json')
    assert rec==load(out/'scores.json') and rec['setup']==digest(out/'setup.json')
    assert meta['spec_sha256']==digest(SPEC)
    spec = load(SPEC)
    assert digest(SPEC.with_suffix('.md'))==spec['plan_sha256']
    for k,h in meta['code'].items():
        assert digest(HERE/(k+'.py'))==h
    for g,o in zip(spec['input']+spec['control']+spec['measurement'],meta['observations'],strict=True):
        assert o['group']==g['group'] and o['metric']==g['metric']
        assert o['count']>=g['min_count'] and o['value']==g['limit']==0
    for n,path in zip((257,258,263,276,281,283,284),paths,strict=True):
        assert meta['f'+str(n)]==digest(path/'verified.json')
    for k,h in rec['raw'].items():
        assert digest(out/(k+'.npz'))==h
    f257,f258,f263,f276,f281,f283,f284 = paths
    assert digest(f257/'train.bin')==load(f257/'verified.json')['splits']['train']['sha']
    assert digest(f281/'pairs.npz')==load(f281/'verified.json')['raw']
    assert digest(f263/'Mean.pt')==load(f263/'verified.json')['updates']['Mean']['weights']
    assert digest(f258/'terminal.pt')==load(f258/'verified.json')['training']['weights']
    assert digest(f283/'maps-8192.pt')==load(f283/'verified.json')['training']['weights']['8192']
    for arm in FITS:
        assert digest(f284/(arm+'.pt'))==load(f284/'verified.json')['training'][arm]['weights']
    assert rec['overlap']==meta['overlap']
    return rec


def parsed(row,side,pieces):
    """Return the literal giver, receiver and object by reading the five slots."""
    i = 1 if side in 'qr' else 4
    a,v,_,_,w,p,b = [pieces[t] for t in row[i:i+7]]
    if v==(b' gave' if i==1 else b' handed') and p==b' to':
        giver,receiver = a,b
    elif v==(b' got' if i==1 else b' received') and p==b' from':
        giver,receiver = b,a
    else:
        return None
    a,b,w = (x[1:].decode('ascii',errors='replace') if x.startswith(b' ') else ''
             for x in (giver,receiver,w))
    return (a,b,w) if a!=b and a in ACTORS and b in ACTORS and w in PAIRS else None


def target(panel,side,data):
    if side=='p':
        return np.stack([r[k*16:k*16+16] for r,k in zip(data,panel['positions'],strict=True)])
    return data


def questions(panel,pieces):
    assert panel['cells'].shape==(1536,5) and set(panel['positions'])==set(range(4))
    contents,events,lex = {},{},{}
    for s,n in [('q',768),('r',768),('e',1536),('p',3072)]:
        rows = panel[s]
        assert rows.dtype==np.uint16 and rows.shape==(n,64 if s=='p' else 16) and rows.max()<10000
        assert len(set(map(bytes,rows)))==n
        assert sorted(np.unique(panel[s+'i']))==list(range(n))
        events[s] = target(panel,s,rows)
        features,strings = [],[]
        for row,block in zip(rows,events[s],strict=True):
            a,b,obj = parsed(block,s,pieces)
            head = pieces[block[1 if s in 'qr' else 4]].decode().strip()
            text = b''.join(pieces[k] for k in row).decode().lower()
            words = re.findall('[a-z]+',text)
            tri = set(zip(text,text[1:],text[2:]))
            features.append((a,b,obj,head,tri,Counter(words),Counter(row.tolist())))
            strings.append(b''.join(pieces[k] for k in block).decode())
        lex[s],contents[s] = features,strings
    rng = np.random.default_rng(2851)
    for z,(row,actors,left,right,offset) in enumerate(np.ndindex(12,8,2,2,4)):
        assert tuple(panel['cells'][z])==(row,actors,left,right,offset)
        q,p = (rng.permutation(4) for _ in range(2))
        assert np.array_equal(panel['oq'][z],q) and np.array_equal(panel['op'][z],p)
        assert np.all(panel['positions'][panel['pi'][z]]==offset)
        for side in 'qrpe':
            order = q if side in 'qr' else p
            ix = panel[side+'i'][z]
            assert len(set(ix))==4
            for i,idx in enumerate(ix):
                m = int(order[i])
                name = actors*2+m//2
                noun = row*4+2*(m%2)+(side!='q')
                first = name^(left if side in 'qr' else right)
                assert lex[side][idx][:4]==(ACTORS[name],ACTORS[name^1],PAIRS[noun],ACTORS[first])
                text = contents[side][idx]
                if side in 'qr':
                    shape = r'Today \w+ (gave|got) a small \w+ (to|from) \w+ while they were playing at the park\.'
                else:
                    shape = r'At the park, \w+ (handed|received) a little \w+ (to|from) \w+ during their game today\.'
                    assert text.startswith(' ')==(offset>0)
                assert re.fullmatch(shape,text.lstrip())
            x = panel[side][ix[np.argsort(order)]]
            assert np.array_equal(np.sort(x[:2],axis=1),np.sort(x[2:],axis=1))
        assert np.array_equal(events['e'][panel['ei'][z]],events['p'][panel['pi'][z]])
    for k in range(4):
        records = panel['p'][panel['positions']==k]
        mask = np.arange(64)//16!=k
        assert len(records)==768 and len(set(map(bytes,records[:,mask])))==1
    return events,lex


def overlaps(panel,f257,f281,rec):
    """Use the final two IDs to screen candidates, then compare every surviving byte."""
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    target_rows = {s:panel[s] for s in 'qre'}
    for s in 'qr':
        a = panel[s].copy()
        a[:,0] = tok.encode(' Today').ids[0]
        target_rows['lead_'+s] = a
    words = {key:set(map(bytes,rows)) for key,rows in target_rows.items()}
    all_words = set.union(*words.values())
    assert len(all_words)==4608
    penultimate = {int(row[-2]) for rows in target_rows.values() for row in rows}
    assert len(penultimate)==2
    a,b = tuple(penultimate)
    dot, = tok.encode('.').ids
    found = {s:set() for s in rec['overlap']}
    def scan(x,group):
        last = x[...,14:-1]
        choose = ((last==a)|(last==b))&(x[...,15:]==dot)
        seq = np.lib.stride_tricks.sliding_window_view(x,16,axis=-1)[choose]
        found[group].update(all_words.intersection(map(bytes,seq)))
    train = np.memmap(f257/'train.bin',mode='r',dtype='<u2')
    n = 10**6
    for start in range(0,len(train)-15,n):
        scan(train[start:start+n+15],'F257')
    with np.load(f281/'pairs.npz') as prior:
        both = np.concatenate((prior['Passage'],prior['Next']),axis=2)
        for data in (both,prior['Synopsis']):
            for i in range(0,len(data),8):
                scan(data[i:i+8],'F281held' if i<16 else 'F281train')
    assert rec['overlap']=={key:{s:len(xs&v) for s,v in words.items()} for key,xs in found.items()}


def readback(panel,pieces,events,saved,actual):
    keep = {}
    for s in 'qrpe':
        v = events[s]
        d = target(panel,s,saved[s])
        assert v.shape==d.shape and saved[s].max()<10000
        true = [parsed(row,s,pieces) for row in v]
        got = [parsed(row,s,pieces) for row in d]
        k = np.array([x==y for x,y in zip(true,got,strict=True)])
        keep[s] = k
        close(k.mean(),actual[s]['arguments'])
        invalid = sum(x is None for x in got)/len(got)
        close(invalid,actual[s]['invalid'])
        close(1-invalid-k.mean(),actual[s]['wrong'])
        close((v==d).all(1).mean(),actual[s]['exact'])
        close((v==d).mean(),actual[s]['event_tokens'])
        close((panel[s]==saved[s]).mean(),actual[s]['tokens'])
        for field,index in [('roles',slice(2)),('noun',2)]:
            correct = sum(y is not None and x[index]==y[index] for x,y in zip(true,got,strict=True))
            close(correct/len(true),actual[s][field])
    return keep


def unpack(path,method,rec):
    keys = {}
    with np.load(path) as data:
        for k,rows in data.items():
            if method=='F258':
                assert rows.dtype==np.float32 and rows.shape[1]==256
                values = rows.astype(float)
            else:
                assert rows.dtype==np.uint8 and rows.shape[1]==1024
                values = rows.view('<f2').astype(float)
            assert np.isfinite(values).all()
            keys[k] = values
            if not k.startswith('cal'):
                info = rec['spread'][method][k]
                counts = Counter(map(bytes,values))
                size = len(values)
                var = np.sum((values-values.mean(0))**2)/size
                top = max(counts.values())/size
                close(info['variance'],var)
                close(info['top'],top)
                assert info['n']==size and info['unique']==len(counts)
                assert info['collapsed']==(var<.001 or top>.05)
    return keys


def score(panel,keys,sides,center):
    def matrix(side):
        x = keys[side].copy()
        if center:
            x -= np.mean(keys['calp' if side=='p' else 'calq'],axis=0)
        return (x/np.maximum(1e-30,np.sqrt((x*x).sum(1,keepdims=True))))[panel[side+'i']]
    return np.einsum('zic,zjc->zij',*map(matrix,sides))


def rules(panel,lex,sides):
    def cosine(x,y):
        dot = sum(x[k]*y[k] for k in x.keys()&y.keys())
        return dot/np.sqrt(sum(v*v for v in x.values())*sum(v*v for v in y.values()))
    q,p = sides
    mat = np.empty((len(EXTRA),1536,4,4))
    for z in range(1536):
        for i,qi in enumerate(panel[q+'i'][z]):
            a,b,w,u,t,x,y = lex[q][qi]
            for j,pj in enumerate(panel[p+'i'][z]):
                c,d,v,h,r,l,m = lex[p][pj]
                role,same = (a,b)==(c,d),PAIRS.index(w)//2==PAIRS.index(v)//2
                mat[:,z,i,j] = [len(t&r)/len(t|r),cosine(x,l),cosine(y,m),u==h,
                                int(role)+int(v==w),role and same,(a,b)==(d,c) and same]
    return dict(zip(EXTRA,mat,strict=True))


def recount(panel,sides,matrix,keep,task):
    """Select competitors in physical order before aggregating by the source label."""
    z = np.arange(len(matrix))[:,None]
    hit,margin,votes,correct = [],[],[],{}
    size = 4 if task=='both' else 2
    for t,s in enumerate(reversed(sides)):
        a = matrix.transpose(0,2,1) if t else matrix
        source,dest = (panel['op'],panel['oq']) if t else (panel['oq'],panel['op'])
        truth = np.argmax(source[:,:,None]==dest[:,None,:],axis=-1)
        diff = source[:,:,None]^dest[:,None,:]
        allow = {'roles':(diff%2==0),'object':(diff<2),'both':(diff<=3)}[task]
        allowed = np.where(allow,a,-np.inf)
        tied = allowed>=np.max(allowed,axis=2,keepdims=True)-1e-9
        weights = tied/tied.sum(axis=2,keepdims=True)
        i = np.argsort(source,axis=1)
        cross = truth[z,i]
        k = np.argsort(np.where(allow,diff,8),axis=2)[z,i,:size]
        votes.append(np.take_along_axis(weights[z,i],k,axis=2))
        hit.append(weights[z,i,cross])
        others = np.where(diff==0,-np.inf,allowed)
        margin.append(a[z,i,cross]-others.max(axis=2)[z,i])
        for name,flags in keep.items():
            correct.setdefault(name,[]).append(flags[s][panel[s+'i'][z,cross]])
    return (np.stack(hit,axis=1),np.stack(votes,axis=1),np.stack(margin,axis=1),
            {name:np.stack(v,axis=1) for name,v in correct.items()})


def grouped(rows,summary):
    scores = rows.reshape(12,8,2,2,4)
    close(scores.mean(axis=(1,2,3,4)),summary['nouns'])
    close(scores.mean(axis=(0,2,3,4)),summary['actors'])
    close(scores.mean(axis=(0,1,2,3)),summary['position'])
    close(scores.mean(axis=(0,1,4)),summary['grammar'])
    close((scores[:,:,0,0].mean()+scores[:,:,1,1].mean())/2,summary['same'])
    close((scores[:,:,0,1].mean()+scores[:,:,1,0].mean())/2,summary['opposite'])


def confidence(draws,rows,entry):
    x = rows.reshape(12,8,-1).mean(axis=2)
    close(np.mean(x),entry['estimate'])
    by_row = x.mean(axis=1)
    close(min(np.delete(by_row,i).mean() for i in range(12)),entry['worst_drop_row'])
    samples = np.dot(draws,x.ravel())/96
    close(np.percentile(samples,[2.5,97.5]),entry['ci95'])


def audit_scores(panel,lex,keep,keys,tag,rec,data,draws):
    sides = VIEWS[tag]
    raw = rules(panel,lex,sides)
    rates = {}
    for name in (*METHODS,*EXTRA):
        observed = data[name+'_sim']
        rates[name] = {}
        fresh = score(panel,keys[name],sides,True) if name in METHODS else raw[name]
        close(fresh,observed)
        if name in METHODS:
            plain = score(panel,keys[name],sides,False)
        for task in ('object','roles','both'):
            if name in METHODS:
                avg = recount(panel,sides,plain,{},task)[0].mean()
                close(avg,rec['uncentered'][tag][name][task])
            metrics = rec['views'][tag][name][task]
            hit,choices,m,flags = recount(panel,sides,observed,keep,task)
            np.testing.assert_array_equal(choices*12,data[name+'_'+task])
            close(metrics['forward'],hit[:,0].mean())
            close(metrics['backward'],hit[:,1].mean())
            close(metrics['fractions'],choices.mean(axis=(0,1,2)))
            close(metrics['complete'],np.all(hit==1,axis=(1,2)).mean())
            assert metrics['strict']==np.sum(hit==1)
            assert metrics['ties']==np.sum(choices.max(axis=3)<1)
            rates[name][task] = hit.mean(axis=(1,2))
            grouped(rates[name][task],metrics)
            confidence(draws,rates[name][task],metrics)
            grouped(m.mean(axis=(1,2)),metrics['margin'])
            close(m.mean(),metrics['margin']['mean'])
            required = set()
            if name in METHODS and name!='F258':
                required.add('F263')
                if name.startswith(('F284','Root')):
                    required.add(name[4:])
            assert set(metrics.get('joint',{}))==required
            for reader in required:
                result = metrics['joint'][reader]
                event = flags[reader]
                gain = event*(hit-1/choices.shape[-1])
                confidence(draws,gain.mean(axis=(1,2)),result['gain'])
                close((event*hit).mean(),result['estimate'])
                close((event*hit)[:,0].mean(),result['forward'])
                close((event*hit)[:,1].mean(),result['backward'])
                close(event.mean()/choices.shape[-1],result['uniform'])
    base = rates.pop('F284Synopsis')
    for name,row in rates.items():
        for task,x in row.items():
            confidence(draws,base[task]-x,rec['paired'][tag][name][task])


def audit(out,f257,f258,f263,f276,f281,f283,f284):
    rec = bindings(out,(f257,f258,f263,f276,f281,f283,f284))
    with np.load(out/'panel.npz') as src:
        panel = dict(src)
    pieces = [bytes.fromhex(x) for x in load(f257/'pieces.json')]
    events,lex = questions(panel,pieces)
    overlaps(panel,f257,f281,rec)
    keep = {}
    for name in ('F263',*FITS):
        with np.load(out/f'read-{name}.npz') as reads:
            keep[name] = readback(panel,pieces,events,reads,rec['detail'][name])
    keys = {name:unpack(out/f'keys-{name}.npz',name,rec) for name in METHODS}
    for name,features in keys.items():
        if name in ('F258','F263'):
            path = f276/('Dense-val.npz' if name=='F258' else 'Mean-val.npz')
        else:
            path = (f283 if name.startswith('F283') else f284)/(name[4:]+'-val.npz')
        with np.load(path) as val:
            for s in 'qp':
                x = val[s+('h' if name=='F258' else 'root' if name.startswith('Root') else 'wire')]
                if name!='F258':
                    x = x.view('<f2')
                np.testing.assert_array_equal(x,features['cal'+s])
    rng = np.random.default_rng(2851)
    def samples(k):
        return np.stack([np.bincount(row,minlength=k) for row in rng.choice(k,size=(5000,k))])
    draws = (samples(12)[:,:,None]*samples(8)[:,None,:]).reshape(5000,96).astype(float)
    for tag in VIEWS:
        with np.load(out/f'scores-{tag}.npz') as data:
            audit_scores(panel,lex,keep,keys,tag,rec,data,draws)
        print('F285 independent recount',tag,flush=True)
    m = rec['views']['main']['F284Synopsis']
    def passes(key):
        k = m[key]
        return min(k['forward'],k['backward'],k['ci95'][0])>.5 and k['estimate']>=.6
    assert rec['object_pass']==passes('object')
    assert rec['role_pass']==(passes('roles') and min(m['roles']['same'],m['roles']['opposite'])>.5)
    assert rec['both_pass']==(min(m['both']['ci95'][0],m['both']['estimate'])>.5)
    info = rec['spread']['F284Synopsis']
    assert rec['spread_pass']==(not info['p']['collapsed'] and not info['q']['collapsed'])
    gains = rec['paired']['main']
    assert rec['gain_pass']==all(gains[k]['both']['ci95'][0]>0 for k in ('F284Shift','Trigram'))
    assert rec['adapt_gain']==(gains['F283Synopsis']['both']['ci95'][0]>0)
    assert rec['detail_over_uniform']==(m['both']['joint']['Synopsis']['gain']['estimate']>0)
    passed = all(rec[k+'_pass'] for k in ('object','role','both','spread','gain'))
    assert rec['decision']==('success' if passed else 'negative')
    print('F285 CPU audit passed',rec['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==9
    audit(*map(Path,sys.argv[1:]))
