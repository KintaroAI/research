"""F365. Independently recover each tree, shortlist, threshold and paired estimate on CPU."""
from pathlib import Path
import re
import sys

import numpy as np

import audit360
from audit257 import load, digest
from audit325 import equal_summary
from audit329 import arrays
from audit352 import refusal

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00353-subword-prekeys.json'
PINS = {'314':'db0775326205317ccf5e7adc855777a3341dd918228b6d8a07f746eee47a0908',
        '332':'2f7a26697702e407b95e8b654ba2ac7e854a7474cb1c40127b44c5b3b34cdbc7',
        '348':'0b9abcd0dede19beadf3ef80247f58836729442419c48634763493b5cc19b64b',
        '360':'682c9a865720b4b97e957ac273f7310e4816356697f634e8a88fbd3482a71e23',
        '361':'9c73b02c60a3bf5ab59b0b397546c2fa0411126c9d808faa1ff034f2926e336f'}
eq = np.testing.assert_array_equal
METHODS = ('Mean','Sign','Rare','Mean+Rare','Sign+Rare')
N = 24576


def archives(data):
    files = {257:'corpus',314:'dose',332:'align',348:'gap',360:'longrecall',361:'shortcut'}
    p = {n:data/f'exp_{n:05d}'/('001_'+name) for n,name in files.items()}
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    for k,h in PINS.items():
        n = int(k)
        d = p[n]
        assert digest(d/'verified.json')==h
        result = load(d/'verified.json')
        assert result==load(d/'scores.json') and result['setup']==digest(d/'setup.json')
        cfg = load(d/'setup.json')
        assert cfg['f257']==digest(p[257]/'verified.json')
        if n in (360,361):
            for tag,value in result['raw'].items():
                assert digest(d/(tag+'.npz'))==value
            for tag,value in cfg['code'].items():
                assert digest(HERE/(tag+'.py'))==value
        if n==314:
            assert digest(d/'Eight.pt')==result['updates']['Eight']['weights']
        if n==332:
            assert digest(d/'Paired.pt')==result['training']['Paired']['weights']
        if n==348:
            assert digest(d/'source.json')==cfg['source']
            assert digest(d/'panel.npz')==load(d/'source.json')['panels']['source']
        if n==360:
            assert cfg['source']==digest(d/'source.json')
            meta = load(d/'source.json')
            for key,ext in [('rows','json'),('panel','npz')]:
                assert digest(d/(key+'.'+ext))==meta[key]
    return p


def normalize(x):
    result = x.astype('f8')
    denom = np.sqrt((result**2).sum(-1,keepdims=True))
    assert denom.min()>1e-8 and np.isfinite(denom).all()
    return result/denom


def vector(packet,chunks):
    keys = packet['pieces']
    assert keys.shape[1:]==(chunks,128) and keys.dtype==np.float16
    means = (keys.sum(1,dtype='f8')/chunks).astype('<f2')
    eq(means,packet['mean'])
    random = np.random.default_rng(3252).standard_normal((512,384),dtype='f4')[:128]
    projected = (random.astype('f8').T @ normalize(means).T).T
    sign = projected>=0
    eq(np.packbits(sign,axis=1),packet['bits'])
    return normalize(means),2.*sign-1.


def floating(z,bank,q,j):
    """Recalculate every stored summary and rescore exactly the visited children."""
    layout,node = z['layout'][j],z['summary'][j]
    order = layout.ravel()
    n = len(order)
    depth = (n//3).bit_length()-1
    eq(np.sort(order),np.arange(n))
    assert node.shape==(2*n//3-2,128) and node.dtype==np.float16
    live = np.ones((len(q),1),dtype='i4')
    offset = 0
    for d in range(1,depth+1):
        count = 1<<d
        direct = bank[order].reshape(count,-1,128).sum(1)
        np.testing.assert_allclose(node[count-2:2*count-2],normalize(direct),rtol=0,atol=.00025)
        next_nodes = np.stack((2*live,2*live+1),axis=-1).reshape(len(q),-1)
        end = offset+next_nodes.shape[1]
        eq(next_nodes,z['path'][j,:,offset:end])
        offset = end
        score = np.empty(next_nodes.shape)
        for i in range(0,len(q),64):
            take = slice(i,i+64)
            score[take] = (q[take,None,:]*node[next_nodes[take]-2]).sum(-1)
        rank = np.argsort(-score,axis=1,kind='stable')[:,:16]
        live = np.take_along_axis(next_nodes,rank,axis=1)
    assert offset==z['path'].shape[-1]
    leaf = layout[live-(1<<depth)].reshape(len(q),-1)
    eq(leaf,z['leaf'][j])
    leaf.sort(axis=1)
    ranked = []
    for i in range(0,len(q),32):
        take = slice(i,i+32)
        score = (bank[leaf[take]]*q[take,None,:]).sum(2)
        rank = np.argsort(-score,axis=1,kind='stable')[:,:4]
        ranked.append(np.take_along_axis(leaf[take],rank,axis=1))
    return np.vstack(ranked)


def all_scores(bank,q):
    # Compute all inner products in the opposite order. Keep all fourth-place
    # ties before applying the bank-address rule rather than sorting every row.
    answers = []
    for i in range(0,len(q),96):
        sims = (bank @ q[i:i+96].T).T
        threshold = np.partition(sims,-4,axis=1)[:,-4]
        for values,cut in zip(sims,threshold,strict=True):
            eligible = np.flatnonzero(values>=cut)
            order = np.argsort(-values[eligible],kind='stable')[:4]
            answers.append(eligible[order])
    return np.asarray(answers)


def merge(a,b):
    merged = []
    for l,r in zip(a,b,strict=True):
        distinct = []
        for pair in zip(l,r,strict=True):
            for candidate in pair:
                if candidate not in distinct:
                    distinct.append(candidate)
        merged.append(distinct[:4])
    return np.asarray(merged)


def rankings(out,src,tag,plan,z,records,questions,letters):
    active,other = [arrays(out/(k+'.npz')) for k in ('active-'+tag,'fill')]
    both = {k:np.vstack((active[k],other[k])) for k in active}
    assert both['direct'].shape==(25344,128)
    key,bits = vector(both,4)
    query,sig = [v.reshape(2,1536,-1) for v in vector(z,6)]
    p0,p1 = [np.argsort(p) for p in plan['query']]
    eq(query[0,p0],query[1,p1])
    old = arrays(src/('trace-'+tag+'-24576.npz'))
    eq(z['reference'],old['reference'])
    eq(z['used'],old['used'])
    x = np.concatenate([arrays(src/(k+'.npz'))['bits'] for k in ('active-'+tag,'fill')])
    original = (2.*np.unpackbits(x,axis=-1)-1.).astype('f4')
    qold = (2.*np.unpackbits(old['qs'],axis=-1)-1.).reshape(2,1536,384).astype('f4')
    scans = arrays(out/('full-'+tag+'.npz'))
    ranking = {k:[] for k in METHODS}
    for j,(bank,order) in enumerate(zip(plan['bank'],plan['query'],strict=True)):
        rare,used,info = audit360.lexical(records[bank],questions[order],letters)
        eq(used,z['used'][j])
        eq(info,z['info'][j])
        ranking['Rare'].append(rare)
        for m,helper,keys,q in [('Mean',floating,key,query),('Sign',audit360.check_tree,bits,sig)]:
            trace = {k:z[m+'-'+k] for k in ('layout','summary','path','leaf')}
            result = helper(trace,keys[bank],q[j],j)
            ranking[m].append(result)
            ranking[m+'+Rare'].append(merge(result,rare))
        for m,a,b in [('Direct',normalize(both['direct'][bank]),query[j]),('Mean',key[bank],query[j]),
                      ('Sign',bits[bank].astype('f4'),sig[j].astype('f4')),('Grouped',original[bank],qold[j])]:
            eq(all_scores(a,b),scans[m][j])
    return {k:np.stack(v) for k,v in ranking.items()},scans


def recount(out,src,tag,plan,z,reference,labels,expected,scans):
    y,yes,no = labels
    q = plan['query'].ravel()
    short = reference['suffix']
    methods,hits,opened,missed = {},{},{},{}
    for name in (*METHODS,'Grouped','Mixed'):
        prior = name in ('Grouped','Mixed')
        d = src if prior else out
        path = tag+('-24576' if prior else '')+'-'+name+'.npz'
        choice = arrays(d/('choice-'+path))
        read = arrays(d/('read-'+path))
        if not prior:
            eq(expected[name],choice['final'])
        if name=='Rare':
            for kind,row in [('read',read),('choice',choice)]:
                old = arrays(src/(kind+'-'+tag+'-24576-Rare.npz'))
                for k,v in row.items():
                    eq(old[k],v)
        rank,accept = refusal(choice['observed'],z['reference'],N,choice)
        finalists = choice['final'].reshape(-1,4)
        found = (finalists==y[:,None]).sum(1)
        assert found.max()<=1 and found[no].sum()==0
        before = finalists[:,0]==y
        after = finalists[np.arange(len(y)),rank]==y
        guard = short[q].copy()
        guard[accept] = read['priced'][accept]
        eq(guard,read['guard'])
        assert all(v.shape==(3072,32) and np.isfinite(v).all() and v.min()>=0 for v in read.values())
        hits[name] = found[yes]
        opened[name],missed[name] = guard[yes],guard[no]
        methods[name] = {}
        for label,take in [('present',yes),('absent',no)]:
            methods[name][label] = dict(found=found[take].sum(),before=before[take].sum(),
                after=after[take].sum(),opened=accept[take].sum(),correct=(accept[take]&after[take]).sum(),
                evidence=choice['gain'][take].mean(),First=read['first'][take].mean(),
                Price=read['priced'][take].mean(),Guard=guard[take].mean())
    full = {}
    for k,v in scans.items():
        same = v.reshape(-1,4)[yes]==y[yes,None]
        present = same.sum(1)
        hits['all-'+k] = present
        full[k] = dict(found=present.sum(),first=same[:,0].sum())
        if k in methods:
            full[k].update(retained=(hits[k]*present).sum(),added=(hits[k]*(1-present)).sum())
    combined = {}
    for k,fuse in [('Mean','Mean+Rare'),('Sign','Sign+Rare'),('Grouped','Mixed')]:
        x,r,m = hits[k],hits['Rare'],hits[fuse]
        assert (m<=x+r).all()
        combined[k] = dict(shared=(x*r).sum(),union=(x+r>0).sum(),both_retained=(x*r*m).sum(),
                           learned_only=(x*(1-r)).sum(),rare_only=((1-x)*r).sum(),
                           added=(m*(1-r)).sum(),displaced=((1-m)*r).sum())
    target = opened['Mean+Rare']
    diff = lambda u,v:audit360.interval((u-v).mean(1))
    effects = dict(coverage=audit360.interval(hits['Mean+Rare']-hits['Rare']),saved=diff(short,target),
                   over_rare=diff(opened['Rare'],target),harm=diff(missed['Mean+Rare'],short),
                   vs_old=diff(opened['Mixed'],target),
                   mean_direct=audit360.interval(hits['all-Mean']-hits['all-Direct']),
                   mean_sign=audit360.interval(hits['all-Mean']-hits['all-Sign']),
                   sign_old=audit360.interval(hits['Sign']-hits['Grouped']),
                   mean_rare=audit360.interval(hits['Mean']-hits['Rare']),
                   mean_saved=diff(short,opened['Mean']),sign_saved=diff(short,opened['Sign']),
                   compressed_saved=diff(short,opened['Sign+Rare']),
                   compressed_vs_rare=diff(opened['Rare'],opened['Sign+Rare']))
    used = z['used'].reshape(-1,5)
    status = audit360.state(dict(**effects,over_grouped=effects['over_rare']))
    return dict(methods=methods,full=full,combined=combined,effects=effects,decision=status,
                work=dict(internal=318,leaves=48,posting_max=used[:,2].max(),scored=used[:,3:].sum(1).mean()),
                references={k:v.mean() for k,v in reference.items()})


def check_bytes(sizes,trace):
    for name,amount in [('Mean',256),('Sign',48)]:
        z = sizes[name]
        parent = trace[name+'-summary'][0]
        layout = trace[name+'-layout'][0]
        assert layout.nbytes==N*4 and parent.nbytes==16382*(256 if name=='Mean' else 768)
        assert z==dict(bytes_per_leaf=amount,nodes=parent.nbytes,addresses=layout.nbytes,
                       leaves=N*amount,total=layout.nbytes+parent.nbytes+N*amount,
                       original_packed=N*64*14//8,original_uint16=N*64*2)


def main(out,data,cache):
    paths = archives(data)
    src = paths[360]
    result = load(out/'verified.json')
    assert result==load(out/'scores.json') and result['setup']==digest(out/'setup.json')
    setup = load(out/'setup.json')
    assert setup['archives']==PINS and setup['spec_sha256']==digest(SPEC)
    assert setup['writer']==load(paths[361]/'setup.json')['frozen']
    assert setup['reader']==load(src/'setup.json')['frozen'][0]
    assert digest(cache/'manifest.json')==load(paths[257]/'setup.json')['manifest']
    for k,h in setup['code'].items():
        assert digest(HERE/(k+'.py'))==h
    for k,h in result['raw'].items():
        assert digest(out/(k+'.npz'))==h
    spec = load(SPEC)
    for gate,row in zip(spec['input']+spec['control']+spec['measurement'],setup['observations'],strict=True):
        assert gate['group']==row['group'] and gate['metric']==row['metric']=='errors'
        assert gate['limit']==row['value']==0 and row['count']>=gate['min_count']
    assert setup['pilot']==load(src/'setup.json')['pilot']
    assert all(setup['pilot']['suffix']-v>=.02 for k,v in setup['pilot'].items() if k!='suffix')
    assert setup['transfer']['agreement']>=.99*4096
    assert all(setup['transfer'][k]['minimum']>=.999 for k in ('query','mean','direct'))
    panel = arrays(src/'panel.npz')
    active = panel['active'][256:]
    fill = panel['fill'][256:]
    eq(active.shape,(1536,288))
    eq(fill.shape,(23808,64))
    letters = [bool(re.search(rb'[a-zA-Z]',bytes.fromhex(s))) for s in load(paths[257]/'pieces.json')]
    plan = arrays(src/'bank-24576.npz')
    rng = np.random.default_rng(3605)
    audit360.assignment(arrays(src/'bank-6144.npz'),6144,rng)
    labels = audit360.assignment(plan,N,rng)
    refs = arrays(out/'references.npz')
    for k,v in arrays(src/'references.npz').items():
        eq(refs[k],v)
    timings = load(out/'timings.json')
    first = None
    for tag,cut in [('96',0),('0',96)]:
        z = arrays(out/('trace-'+tag+'.npz'))
        check_bytes(result['footprint'],z)
        if first is None:
            first = z
        else:
            for field in ('mean','pieces','bits','reference'):
                eq(z[field],first[field])
        records = np.vstack((active[:,cut:cut+64],fill))
        r = dict(suffix=refs['suffix'],full=refs['full'],located=refs['located-'+tag])
        ranked,scans = rankings(out,src,tag,plan,z,records,active[:,160:256],letters)
        values = recount(out,src,tag,plan,z,r,labels,ranked,scans)
        equal_summary(result['conditions'][tag],values)
        for k in METHODS:
            clock = timings[tag][k]
            total = sum(v for k,v in clock.items() if k!='total' and not k.startswith('control-'))
            assert min(clock.values())>0 and abs(total-clock['total'])<1e-10
        print('CPU matched gap',tag,values['decision'],flush=True)
    assert result['decision']==result['conditions']['96']['decision']
    print('Primary',result['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    main(*map(Path,sys.argv[1:]))
