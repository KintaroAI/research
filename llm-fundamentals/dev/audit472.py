"""F472. Recount every event, shortlist decision and paired comparison on CPU."""
from collections import Counter
import hashlib
import math
from pathlib import Path
import sys

import numpy as np

import audit416
import audit443
import audit451
import audit460
import audit467
from audit257 import digest,load
from audit329 import arrays

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00460-subword-lexvote.json'
PIN = '83fe3f74961dc65e5138e226ab9906bae57d604ad3aa17c1355aec1b011d1353'
PANELS = ('F460','F455')
NAMES = ('Even','Blend','Shift','Literal','Singles','Pairs','Count')
eq = np.testing.assert_array_equal
near = audit451.near


def validate(out,root):
    src = root/'exp_00467/001_depthbudget'
    _,rule,model,fixed,paths,panels = audit467.validate(src,root)
    result = load(out/'verified.json')
    cfg = load(out/'setup.json')
    assert result==load(out/'scores.json') and digest(out/'setup.json')==result['setup']
    assert digest(src/'verified.json')==cfg['f467']==PIN
    assert cfg['spec_sha256']==digest(SPEC) and load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for k in ('rule','device','pilot','frozen'):
        assert cfg[k]==load(src/'setup.json')[k]
    for mod,h in cfg['code'].items():
        assert digest(HERE/(mod+'.py'))==h
    assert len(result['raw'])==76 and result['timing_sha']==digest(out/'timings.json')
    for key,h in result['raw'].items():
        assert digest(out/(key+'.npz'))==h
    tok = load(root/'exp_00257/001_corpus/pieces.json')
    letters = np.array([any(65<=b<=90 or 97<=b<=122 for b in bytes.fromhex(t)) for t in tok])
    eq(letters,model['letters'])
    assert hashlib.sha256(letters).hexdigest()==cfg['letters']
    return result,rule,fixed,paths,panels,src,letters


def events(row,letters):
    values = row.astype('i4')
    ok = letters[values]
    joined = (values[:-1]+1)*10000+values[1:]
    return set(values[ok].tolist()+joined[ok[:-1]|ok[1:]].tolist())


def check_space(space,terms,n):
    size = len(terms)
    assert space['n']==n and space['keys']==size
    assert space['packed']==10016+8*size
    assert space['updates']==sum(terms.values())
    assert space['singles']==sum(z<10000 for z in terms)
    assert space['table']==sys.getsizeof(dict.fromkeys(range(size)))
    assert space['flags']==sys.getsizeof(np.empty(10000,bool))
    assert size<=space['objects']<=2*size+2
    assert space['integer']==space['objects']*sys.getsizeof(0)
    assert space['storage']==sum(space[k] for k in ('integer','table','flags'))


def recount(info,archive,txt,q,letters,padded):
    # Build each whole prefix from scratch. The main run uses online updates.
    records = [events(row,letters) for row in txt]
    counts = Counter(t for terms in records for t in terms)
    check_space(info['space'],counts,len(txt))
    eq(archive['df'],np.array(sorted(counts.items())))
    rate = {t:math.log2((len(txt)+1)/(df+1)) for t,df in counts.items()}
    rows = len(q)
    size = np.zeros((rows,16),int)
    weights = np.zeros((rows,15,3))
    hits = np.zeros((rows,15,2),int)
    for i,ids in enumerate(archive['short']):
        query = events(q[i],letters)
        size[i,0] = len(query)
        for j,addr in enumerate(ids[1:]):
            size[i,j+1] = len(records[addr])
            shared = sorted(t for t in records[addr] if t in query)
            x = [t for t in shared if t<10000]
            y = shared[len(x):]
            hits[i,j] = len(x),len(y)
            for k,span in enumerate((shared,x,y)):
                weights[i,j,k] = math.fsum(rate[t] for t in span)
    for k,arr in (('counts',hits),('sizes',size),('weights',weights)):
        eq(archive[k],arr)
    ids = np.arange(padded)%rows
    sizes,seen = size[ids],hits[ids]
    expected = dict(queries=padded,query_terms=sizes[:,0].sum(),record_terms=sizes[:,1:].sum(),
                    word_hits=seen[:,:,0].sum(),pair_hits=seen[:,:,1].sum(),record_ids=padded*1920,
                    support_limit=sum(min(a,b) for a,*tail in sizes.tolist() for b in tail))
    assert info['cost']==expected


def choice(name,archive,q):
    ids,w,c = [archive[k] for k in ('short','weights','counts')]
    answer = np.zeros((len(q),2),int)
    answer[:,0] = ids[:,0]
    for j,row in enumerate(q):
        if name=='Even':
            answer[j,1] = ids[j,1]
            continue
        if name=='Count':
            scores = c[j].sum(1)
        else:
            axis = 1 if name=='Singles' else 2 if name=='Pairs' else 0
            scores = w[j,:,axis]
        if name=='Shift':
            scores = np.roll(scores,-1-int(row.sum()%14))
        # Count strict superiors by binary search. A tied lexical score
        # has the same rank for every record.
        ranks = np.searchsorted(np.sort(-scores),-scores)
        if name!='Literal':
            ranks += np.arange(15)
        answer[j,1] = ids[j,1+int(np.argmin(ranks))]
    return answer


def shortlist(opened,q,raw):
    rows = []
    for j in range(0,len(q),32):
        take = slice(j,j+32)
        ids = np.sort(opened[take])
        score = (q[take,None]*raw[ids]).sum(-1)
        best = np.argsort(-score,kind='stable')[:,:16]
        rows.append(np.take_along_axis(ids,best,axis=1))
    return np.vstack(rows)


def place(short,y):
    out = np.zeros(len(y),int)
    r,c = np.where(short==y[:,None])
    assert len(r)==len(np.unique(r))
    out[r] = c+1
    return out


def bank(out,doc,rule,fixed,paths,panels,src,letters,p,b):
    data = panels[p]
    if p=='F460':
        mapping = {k:j for j,k in enumerate(data['selected'])}
        asked = np.array([mapping[k] for k in data['query'][b]])
        where = {k:j for j,k in enumerate(data['bank'][b])}
        y = np.array([where.get(k,-1) for k in data['query'][b]])
        txt = data['table'][data['bank'][b]]
        q = data['obs'][asked,224:320]
        packet = arrays(paths[p]/f'b{b}-keys.npz')
    else:
        txt,q,asked,y = audit443.source(data,96,b)
        packet = arrays(fixed/f'g96-b{b}-route.npz')
    query = audit416.unit(packet['v'])
    results = {}
    for wave in (56,64):
        prefix = p+f'-b{b}-{wave}-'
        n = wave*384
        ref = arrays(src/(prefix+'Even.npz'))
        seen = ref['visited']
        assert seen.shape==(len(q),192) and seen.min()>=0 and seen.max()<n
        ids = shortlist(seen,query,packet['key'])
        features = arrays(out/(prefix+'features.npz'))
        eq(ids,features['short'])
        eq(ids[:,:2],ref['final'])
        cost = doc['work'][p][b][str(wave)]
        recount(cost,features,txt[:n],q,letters,2048 if p=='F460' else 1536)
        prices = arrays(out/(prefix+'read.npz'))
        old = arrays(src/(prefix+'read.npz'))
        for k in ('recent','located','Even-full','Even-mix'):
            eq(prices[k],old[k])
        rows = dict(asked=asked,source=y,recent=prices['recent'].mean(1),
                    located=prices['located'].mean(1),place=place(ids,y))
        for name in NAMES:
            state = arrays(out/(prefix+name+'.npz'))
            if name=='Even':
                for k,v in state.items():
                    eq(v,ref[k])
            expected = choice(name,features,q)
            eq(expected,state['final'])
            rows[name+'-slot'] = place(ids,expected[:,1])
            state['24576-visited'] = seen
            audit451.read(rows,rule,state,prices,name,y)
            rows[name+'-slots'] = (seen>=n-1536).sum(1)
        results[wave] = rows
        print('Confirmed events, counter work, rankings and mixture predictions',p,b,wave,flush=True)
    return results


def counts(record,t,name,take):
    select = lambda k:t[k][0,take]
    place = select('place')
    covered = select(name+'-covered')
    chosen = select(name+'-won')
    assert record['n']==take.sum() and record['reached']==select(name+'-reached').sum()
    assert record['short']==(place>0).sum() and record['first']==(place==1).sum()
    assert record['second']==(place==select(name+'-slot')).sum()
    assert record['covered']==covered.sum() and record['chosen']==chosen.sum()
    diff = covered.astype(int)-select('Even-covered')
    assert record['gains']==(diff>0).sum() and record['losses']==(diff<0).sum()
    diff = chosen.astype(int)-select('Even-won')
    assert record['wins']==(diff>0).sum() and record['displaced']==(diff<0).sum()
    eq(record['history'],[(place==j).sum() for j in range(17)])
    for j,k in enumerate(('present','missing')):
        assert record['accepted'][j]==t[name+'-accepted'][j,take].sum()
        assert record['changed'][j]==(t[name+'-slot'][j,take]>2).sum()
        near(record[k],t[name][j,take].mean())


def check(t,orig,banks,p,wave,report):
    y = np.r_[banks[0]['source'],banks[1]['source']]
    ids = np.r_[banks[0]['asked'],banks[1]['asked']]
    wanted = np.sort(ids[(y>=0)&(y<wave*384)])
    for j,flag in enumerate((y>=0,y<0)):
        eligible = np.flatnonzero(flag&np.isin(ids,wanted))
        keep = eligible[np.argsort(ids[eligible])]
        eq(ids[keep],wanted)
        for k in banks[0]:
            near(t[k][j],np.r_[banks[0][k],banks[1][k]][keep])
    for k in t:
        if k in orig and (k in ('asked','source','located','recent','Static') or k.startswith('Even')):
            eq(t[k],orig[k])
    ci = audit460.sampler(len(wanted),wave+(4720 if p=='F460' else 4820))
    full = np.ones(len(wanted),bool)
    for k in NAMES:
        z = report[k]
        counts(z['all'],t,k,full)
        counts(z['latest'],t,k,t['source'][0]>=(wave-4)*384)
        audit460.compare(ci,z['even'],t,k,'Even',full)
        if k=='Blend':
            audit460.compare(ci,z['shift'],t,k,'Shift',full)
        if wave==64:
            near(z['static'],orig['Static'][0].mean())
            near(z['kept'],t[k][0].mean()/z['static'])


def decision(x):
    point = clear = True
    for p in PANELS:
        a = x[p]['64']['Blend']
        row = a['even']
        point &= row['coverage'][0]>=-.02 and row['delta'][0]>0 and a['shift']['delta'][0]>0
        clear &= row['coverage'][1]>=-.05
        for label in ('missing','relative'):
            point &= row[label][0]>-.001
            clear &= row[label][1]>-.001
        if p=='F460':
            clear &= min(row['delta'][1],a['shift']['delta'][1])>0
    assert x['decision']==('negative' if not point else 'success' if clear else 'inconclusive')


def timing(times,answer):
    for p in PANELS:
        for wave in ('56','64'):
            a,b = [r[wave] for r in times[p]]
            assert min(*a.values(),*b.values())>0
            x = answer[p][wave]
            near(x['extend'],[a['extend'],b['extend']])
            for k in ('sort','lookup'):
                near(x[k],a[k]+b[k])
            for k in NAMES:
                near(x['choose'][k],a[k]+b[k])


def main(out,root):
    doc,rule,fixed,paths,panels,src,letters = validate(out,root)
    timing(load(out/'timings.json'),doc['timing'])
    for p in PANELS:
        banks = [bank(out,doc,rule,fixed,paths,panels,src,letters,p,b) for b in (0,1)]
        for wave in (56,64):
            tag = p+f'-paired{wave}.npz'
            t,orig = arrays(out/tag),arrays(src/tag)
            check(t,orig,[b[wave] for b in banks],p,wave,doc[p][str(wave)])
            if wave==64:
                ok = (orig['rank'][0]>=3)&(orig['rank'][0]<=16)
                ok &= orig['Even-reached'][0]&~orig['Even-covered'][0]
                assert ok.sum()==(274 if p=='F460' else 199)
                assert (t['place'][0,ok]>=3).all()
            print('Confirmed support, paired intervals and safeguards',p,wave,flush=True)
    decision(doc)
    print('Literal vote verified',doc['decision'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    main(*map(Path,sys.argv[1:]))
