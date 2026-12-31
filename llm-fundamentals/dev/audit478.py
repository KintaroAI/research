"""F478. Reconstruct both large archives, rerankings and paired decisions on CPU."""
from collections import Counter,defaultdict
from hashlib import sha256
import math
from pathlib import Path
import sys

import numpy as np
import tokenizers

import audit311
import audit370
import audit416
import audit451
import audit467
import audit472
from audit257 import digest,load
from audit329 import arrays
from freshnames_panel import documents
from recall_panel import BLANK
from story_corpus import BASE,canonical

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00466-subword-lexbank.json'
PIN = 'a83b74c83ef0224687d911fcb38e938dab3318f985c4cdd236be460600032504'
N = 49152
NAMES = ('Even','Literal','Shift','Blend','Rare','RareKeys')
eq = np.testing.assert_array_equal
near = audit451.near


def validate(out,root):
    _,rule,model,_,_,_ = audit467.validate(root/'exp_00467/001_depthbudget',root)
    src = root/'exp_00472/001_lexvote'
    cfg = load(out/'setup.json')
    report = load(out/'verified.json')
    assert cfg['f472']==digest(src/'verified.json')==PIN
    assert digest(src/'setup.json')==load(src/'verified.json')['setup']
    for k in ('rule','device','frozen','letters'):
        assert cfg[k]==load(src/'setup.json')[k]
    assert cfg['rule']==rule
    assert report==load(out/'scores.json') and digest(out/'setup.json')==report['setup']
    assert digest(out/'timings.json')==report['timing_sha']
    assert digest(SPEC)==cfg['spec_sha256'] and load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    assert len(report['raw'])==21
    # Source data, choices, costs and support must match the first GPU replay.
    files = [(tag+'.npz',h) for tag,h in sorted(report['raw'].items())]
    files.extend([('sources.npz',cfg['sources']),('rows.json',cfg['origins'])])
    manifest = ''.join(f'{h}  {k}\n' for k,h in files)
    assert sha256(manifest.encode()).hexdigest()==(
        '55f09ee310e3fea29c5af01748b0f3f6753cb4e88f3a99f81d82683367ba2b02')
    for k,h in report['raw'].items():
        assert digest(out/(k+'.npz'))==h
    for k,h in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==h
    for row in cfg['pilot']:
        assert min(row['recent'],row['rotated'])-row['known']>=.02
    assert all(x['value']==0 for x in cfg['observations'])
    assert digest(out/'rows.json')==cfg['origins'] and digest(out/'sources.npz')==cfg['sources']
    for row in load(out/'timings.json').values():
        assert min(row.values())>0
    return cfg,report,rule,model


def origins(out,root,cfg):
    rows = load(out/'rows.json')
    packet = arrays(out/'sources.npz')
    n = cfg['screen']['n']
    assert n in (1536,2048,2560,3072)
    seen = set(documents(rows))
    assert len(seen)==N+n//2+256
    for k in (228,235,242,325,329,333,342,348,358,360,363,370,376,386,413):
        src = next((root/f'exp_{k:05d}').glob('001_*'))
        if k<300:
            doc = load(src/'setup.json')
            held = set(documents([doc['pilot'],doc['rows']]))
        elif k==333:
            held = {bytes.fromhex(t) for x in load(src/'rows.json') for _,_,t in x['docs']}
        else:
            held = set(documents(load(src/('panel.json' if k==363 else 'rows.json'))))
        if k==342:
            assert len(seen&held)==cfg['screen']['F342_distractors_only']['fill']
            assert held.isdisjoint(documents([rows['pilot'],rows['active']]))
        else:
            assert seen.isdisjoint(held)
    f = root/'exp_00257/001_corpus'
    pieces = [bytes.fromhex(s) for s in load(f/'pieces.json')]
    letters = np.array([any(65<=c<=90 or 97<=c<=122 for c in w) for w in pieces])
    assert sha256(letters).hexdigest()==cfg['letters']
    tok = tokenizers.Tokenizer.from_file(str(f/'tokenizer.json'))
    for i,shard in enumerate(('data41.json','data45.json')):
        assert digest(BASE/shard)==cfg['screen']['shards'][shard]
        texts = [v['story'].strip() for v in load(BASE/shard)]
        for k,size in (('pilot',128),('active',n//2),('fill',N//2-n//4)):
            assert len(rows[k])==len(packet[k])==2*size
            for j in range(i*size,(i+1)*size):
                m,x = rows[k][j],packet[k][j]
                assert m['shard']==shard
                text = texts[m['index']]
                assert m['doc']==canonical(text).hex()
                seq = tok.encode(text,add_special_tokens=False).ids
                start = m['offset']
                assert len(seq)>=194 and 0<start<len(seq)-len(x)
                eq(x,seq[start:start+len(x)])
                assert not BLANK.search(b''.join(pieces[v] for v in x))
    active = np.vstack((packet['active'],packet['pilot']))
    x = np.vstack((active[:,:128],packet['fill']))
    train = np.memmap(f/'train.bin',mode='r',dtype='<u2')
    for windows in (np.vstack((x[:,:64],x[:,64:])),active[:,224:320],active[:,224:],active[:,320:]):
        assert not audit311.overlap(train,windows).any()
    for a in (x,x[:,64:],active[:,224:320],active[:,320:]):
        assert len(set(map(bytes,a)))==len(a)
    for b in (0,1):
        bank = np.r_[np.arange(n).reshape(2,2,-1)[:,b].ravel(),np.arange(n,n//2+N)]
        eq(packet['bank'][b],np.random.default_rng([4783,b]).permutation(bank))
        eq(packet['ask'][b],np.random.default_rng([4784,b]).permutation(n))
    print('Rebuilt balanced spans, validated training filters and source exclusions',flush=True)
    return packet,letters


def work(build,cost):
    ledger = build['ledger']
    assert ledger.shape==(128,11)
    assert cost['summaries']==1150 and cost['leaves']==192 and cost['hybrid']==15
    assert cost['positions']=={arm:1302 for arm in NAMES}
    for n,actual in enumerate(ledger,1):
        merges = (n&-n).bit_length()-1
        writes = [384]+[384<<j for j in (3,4,5) if j<=merges]
        part = sum(m*((m//3).bit_length()-1) for m in writes)
        above = sum(-(-n//(1<<j)) for j in range(1,(n-1).bit_length()+1))
        front = [384<<j for j in range(8) if n&(1<<j)]
        links = above-sum(m//384-1 for m in front)+merges-len(writes)+1
        reset = sum(m*7*((m//3).bit_length()-1) for m in front)
        eq(actual,[len(writes),merges,sum(writes),sum(m//3-1 for m in writes),
                   part,7*part,0,sum(2*m//3-1 for m in writes),links,reset,max(writes)])
    fields = ('published','rebuilt','remapped','splits','split_rows','projected',
              'align','summaries','bridge','reset','largest')
    for j,k in enumerate(fields):
        assert cost['build'][k]==(ledger[:,j].max() if k=='largest' else ledger[:,j].sum())
    text = N*256
    meta = 8+8*(1+2*(4+128*8))
    assert cost['tree']==dict(text=text,keys=text,order=4*N,nodes=32767*256,meta=meta,
                             total=2*text+N*4+32767*256+meta,used_meta=8+8+4+128*8)


def lexical(x,q,letters,build,path,cost):
    # CPU audit may cache full event sets. The active algorithms reconstruct
    # a set only for a nominated candidate, with separate storage accounting.
    audit472.recount(dict(space=cost['counter'],cost=cost['literal']),
                     dict(path,df=build['df']),x,q,letters,len(q))
    records = [audit472.events(row,letters) for row in x]
    count = Counter()
    posting = defaultdict(list)
    for j,terms in enumerate(records):
        count.update(terms)
        for k in terms:
            if count[k]<=16:
                posting[k].append(j)
    totals = sum(map(len,posting.values()))
    space = cost['extra_postings']
    assert space['postings']==totals and space['packed']==4*(len(count)+1+totals)
    assert space['storage']==space['integer']+space['table']
    assert 0<=space['integer']<=N*sys.getsizeof(0)
    # Account for spare list capacity in the same allocation pattern as
    # the writer. The independently built defaultdict starts empty.
    allocated = [0]
    prototype = [0]
    for size in range(1,17):
        allocated.append(sys.getsizeof(prototype))
        prototype.append(0)
    expected = sum(allocated[len(v)] for v in posting.values())
    assert space['table']==sys.getsizeof(dict(posting))+expected
    rate = {k:math.log2((N+1)/(v+1)) for k,v in count.items()}
    expected = []
    for i,row in enumerate(q):
        clues = audit472.events(row,letters)
        top = sorted((count[k],k) for k in clues if k in count)[:16]
        visited = [j for _,k in top for j in posting[k]]
        seen = sorted(set(visited))
        supplement = [j for j in range(16) if j not in seen][:max(0,16-len(seen))]
        candidates = seen+supplement
        scores = [math.fsum(rate[k] for k in sorted(records[j] & clues)) for j in candidates]
        ids = np.lexsort((candidates,np.negative(scores)))
        size = len(ids)
        eq(path['pool'][i,:size],np.asarray(candidates)[ids])
        eq(path['scores'][i,:size],np.asarray(scores)[ids])
        assert (path['pool'][i,size:]==-1).all() and (path['scores'][i,size:]==0).all()
        examined = sum(len(records[j]) for j in candidates)
        hits = sum(len(records[j]&clues) for j in candidates)
        expected.append([len(clues),len(top),len(visited),len(seen),len(supplement),examined,hits])
    eq(path['work'],expected)
    p = np.asarray(expected)
    a,b,c,d,e,f,g = p.sum(0)
    assert cost['rare']==dict(terms=a,clues=b,visits=c,max_visits=p[:,2].max(),union=d,
             fallbacks=np.count_nonzero(p[:,4]),fallback_rows=e,record_ids=128*(d+e),
             candidates=d+e,record_terms=f,matches=g)


def verify_choices(name,z,q,v,key):
    if name in ('Even','Literal','Blend'):
        return audit472.choice(name,z,q)
    if name=='Shift':
        weights = z['weights'][:,:,0]
        offset = q.astype('i8').sum(1)%14+1
        second = [np.roll(row,-j).argmax()+1 for row,j in zip(weights,offset,strict=True)]
        return np.c_[z['short'][:,0],z['short'][np.arange(len(q)),second]]
    rare = z['pool']
    if name=='Rare':
        return rare[:,:2]
    old = np.sort(rare[:,1:16])
    best = (key[old]*v[:,None]).sum(-1).argmax(1)
    return np.c_[rare[:,0],old[np.arange(len(q)),best]]


def bank(out,doc,data,rule,model,letters,b):
    tag = f'b{b}-'
    ask = data['ask'][b]
    mapping = {i:t for t,i in enumerate(data['bank'][b])}
    y = np.array([mapping.get(i,-1) for i in ask])
    x = np.vstack([data['active'][:,:128],data['fill']])[data['bank'][b]]
    q = data['active'][ask,224:320]
    keys = arrays(out/(tag+'keys.npz'))
    first = audit370.compare_key(model,x[:,:64],keys['earlier'])
    end = audit370.compare_key(model,x[:,64:],keys['anchor'])
    raw = keys['key']
    eq(raw,(first+end).astype('f2'))
    v = audit370.compare_key(model,q,keys['v'])
    unit = audit416.unit(raw)
    order = np.vstack([j+audit451.layouts(unit[j:j+12288])(12288,'Static')
                       for j in range(0,N,12288)])
    build = arrays(out/(tag+'tree.npz'))
    z = arrays(out/(tag+'search.npz'))
    eq(order,build['order'])
    eq(build['frontier'],[[0,N]])
    stack = audit451.layers(unit,order)
    eq(build['summary'],np.vstack(stack))
    path,seen,top = audit451.route(raw,v,order,stack,N)
    eq(path,z['path'])
    eq(seen,z['visited'])
    eq(z['short'],audit472.shortlist(seen,v,raw))
    eq(top,z['short'][:,:2])
    costs = doc['work'][str(b)]
    assert costs['queries']==len(y)
    work(build,costs)
    lexical(x,q,letters,build,z,costs)
    reads = arrays(out/(tag+'read.npz'))
    rows = dict(asked=ask,source=y,recent=reads['recent'].mean(1),located=reads['located'].mean(1))
    for arm in NAMES:
        state = arrays(out/(tag+arm+'.npz'))
        final = verify_choices(arm,z,q,v,raw)
        eq(state['final'],final)
        # This field name is inherited from F451. Distinguish absent
        # labels (-1) from unused padding by changing the latter to N.
        found = np.where(z['pool']<0,N,z['pool']) if arm.startswith('Rare') else seen
        short = found[:,:16] if arm.startswith('Rare') else z['short']
        state['24576-visited'] = found
        audit451.read(rows,rule,state,reads,arm,y)
        rows[arm+'-place'] = audit472.place(short,y)
        rows[arm+'-slot'] = audit472.place(short,final[:,1])
    print('Validated chronological blocks, words, price and predictive costs',b,flush=True)
    return rows


def decision(rows):
    def status(point,interval):
        return ('success' if interval else 'inconclusive') if point else 'negative'
    def guards(x,i):
        return (x['coverage'][i]>=(-.02 if not i else -.05)
                and x['missing'][i]>-.001 and x['relative'][i]>-.001)
    even,shift,a,b = (rows['Literal_'+k] for k in ('Even','Shift','Rare','RareKeys'))
    def better(bases,checks):
        p = all(r['delta'][0]>0 and min(r['shards'])>0 for r in bases)
        low = all(r['delta'][1]>0 for r in bases)
        return status(p and all(guards(r,0) for r in checks),
                      low and all(guards(r,1) for r in checks))
    substitute = {}
    for k in ('Rare','RareKeys'):
        x = rows[k+'_Literal']
        verdict = status(guards(x,0) and x['keep95'][0]>=0,guards(x,1) and x['keep90'][1]>=0)
        if even['present'][0]<.01 or even['present'][1]<=0:
            verdict = 'inconclusive'
        substitute[k] = verdict
    return dict(direct=better((even,shift),[even]),tree=better((a,b),(a,b)),substitute=substitute)


def aggregate(rows,table,report):
    source = np.r_[rows[0]['source'],rows[1]['source']]
    ids = np.r_[rows[0]['asked'],rows[1]['asked']]
    n = len(ids)//2
    assert set(rows[0])==set(table)==set(rows[1])
    for i,test in enumerate((source>=0,source<0)):
        order = np.flatnonzero(test)
        rank = order[np.argsort(ids[order])]
        eq(ids[rank],np.arange(n))
        for k,v in table.items():
            near(v[i],np.r_[rows[0][k],rows[1][k]][rank])
    draws = np.random.default_rng(4780).integers(n//2,size=(5000,n))
    draws[:,n//2:] += n//2

    def ci(row,v):
        mu = np.concatenate([v[ix].mean(1) for ix in np.split(draws,25)])
        near(row,[v.mean(),*np.quantile(mu,[.025,.975])])

    near(report['recent'],table['recent'][0].mean())
    ci(report['located'],table['recent'][0]-table['located'][0])
    for k in NAMES:
        for group,take in [('all',np.arange(n)),('s41',np.arange(n//2)),('s45',np.arange(n//2,n))]:
            d = report['details'][k][group]
            place = table[k+'-place'][0,take]
            slot = table[k+'-slot'][:,take]
            assert d['n']==len(take)
            assert d['short']==np.count_nonzero(place)
            assert d['first']==np.count_nonzero(place==1)
            assert d['second']==np.count_nonzero(place==slot[0])
            assert d['finalists']==table[k+'-covered'][0,take].sum()==d['first']+d['second']
            assert d['chosen']==table[k+'-won'][0,take].sum()
            assert d['reached']==table[k+'-reached'][0,take].sum()
            eq(d['accepted'],table[k+'-accepted'][:,take].sum(1))
            eq(d['changed'],(slot!=2).sum(1))
            near([d['present'],d['missing']],table[k][:,take].mean(1))
    for name,d in report['changes'].items():
        a,b = name.split('_')
        x,y = table[a],table[b]
        ci(d['present'],x[0])
        ci(d['missing'],x[1])
        ci(d['relative'],x[1]-y[1])
        ci(d['delta'],x[0]-y[0])
        near(d['shards'],[u.mean() for u in np.split(x[0]-y[0],2)])
        for k in ('covered','won'):
            diff = table[a+'-'+k][0].astype(int)-table[b+'-'+k][0]
            eq(d[k],[(diff==1).sum(),(diff==-1).sum()])
            if k=='covered':
                ci(d['coverage'],diff)
        if b=='Literal':
            ci(d['keep90'],x[0]-.90*y[0])
            ci(d['keep95'],x[0]-.95*y[0])
            if y[0].sum():
                near(d['retained'],x[0].sum()/y[0].sum())
            else:
                assert d['retained'] is None
    assert report['decision']==decision(report['changes'])


def main(out,root):
    cfg,report,rule,model = validate(out,root)
    data,letters = origins(out,root,cfg)
    eq(letters,model['letters'])
    rows = [bank(out,report,data,rule,model,letters,b) for b in (0,1)]
    aggregate(rows,arrays(out/'paired.npz'),report)
    print('Verified both support directions, margins, bootstrap and decisions',report['decision'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    main(*map(Path,sys.argv[1:]))
