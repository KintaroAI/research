"""F370. Rebuild story cuts, hard negatives, model keys and all spending gates on CPU."""
from collections import defaultdict
from pathlib import Path
import math
import re
import sys

import numpy as np
from tokenizers import Tokenizer

import audit360
import audit365
import offset_panel as panel
from audit257 import digest,load
from audit311 import overlap
from audit325 import equal_summary,canonical
from audit329 import arrays
from audit352 import refusal
from story_corpus import BASE

eq = np.testing.assert_array_equal
ARMS = ('Hard','Random')


def source(out,data,cache):
    p,_,_ = panel.inputs(data,cache)
    src = load(out/'source.json')
    assert src['pins']==panel.PINS and src['spec']==digest(panel.SPEC) and src['code']==panel.code()
    assert digest(out/'panel.npz')==src['panel'] and digest(out/'rows.json')==src['rows']
    return p


def check_draws(rows,fields):
    rng = np.random.default_rng(3703)
    for key,n in [('fit',32768),('dev',2048),('fill',14336)]:
        order = [(x['shard'],x['index']) for x in rows[key]]
        assert len(set(order))==len(order)==n
        sorted_rows = sorted(order)
        assert order==[sorted_rows[j] for j in rng.permutation(n)]
    for size in (2048,12288,16384):
        eq(fields['bank_'+str(size)],rng.permutation(size))
        eq(fields['query_'+str(size)],rng.permutation(2048))
    random = np.random.default_rng(3704)
    negative = fields['Random']
    for i,x in enumerate(negative):
        a,b = random.choice(32767,2,replace=False)
        assert x[0]==a+int(a>=i) and x[1]==b+int(b>=i)
    for key in ARMS:
        ids = fields[key]
        assert ids.shape==(32768,2) and ids.min()>=0 and ids.max()<32768
        assert (ids[:,0]!=ids[:,1]).all() and not (ids==np.arange(32768)[:,None]).any()


def rebuild(out,p,fields,features):
    rows = load(out/'rows.json')
    check_draws(rows,fields)
    reserved = {v['doc'] for z in load(p[360]/'rows.json').values() for v in z}
    grouped = defaultdict(list)
    docs = set()
    for key in ('fit','dev','fill'):
        width = 64 if key=='fill' else 288
        assert fields[key].shape==(len(rows[key]),width)
        for r,x in zip(rows[key],fields[key],strict=True):
            shard = int(r['shard'][4:6])
            assert (2<=shard<=15) if key=='fit' else (16<=shard<=19)
            assert r['doc'] not in docs and r['doc'] not in reserved
            docs.add(r['doc'])
            grouped[r['shard']].append((r,x))
    assert len(docs)==49152
    f = p[257]
    tok = Tokenizer.from_file(str(f/'tokenizer.json'))
    pieces = [bytes.fromhex(t) for t in load(f/'pieces.json')]
    letters = np.asarray([bool(re.search(rb'[a-zA-Z]',v)) for v in pieces])
    eq(letters,features['letters'])
    for shard,items in grouped.items():
        stories = load(BASE/shard)
        for r,x in items:
            s = stories[r['index']]['story'].strip()
            assert canonical(s)==r['doc']
            ids = tok.encode(s,add_special_tokens=False).ids
            start,end = r['offset'],r['offset']+len(x)
            assert len(ids)>=max(194,len(x)+2) and start>0 and end<len(ids)
            eq(ids[start:end],x)
            assert b''.join(pieces[t] for t in ids)==s.encode()
            assert re.search(rb'\n[ \t\r]*\n',b''.join(pieces[t] for t in x)) is None
        del stories
    xy = np.concatenate((fields['fit'],fields['dev']))
    records = np.vstack((xy[:,:64],fields['fill']))
    queries = xy[:,160:256]
    for v in (records,queries):
        assert len(set(map(bytes,v)))==len(v) and letters[v].any(1).all()
    print('Rebuilt 49,152 distinct original story windows and both assignments',flush=True)
    train = np.memmap(f/'train.bin',dtype='<u2',mode='r')
    for group in (xy,fields['fill']):
        assert overlap(train,group).all()
    print('Every selected window independently located in F257 train',flush=True)
    # Count training document occurrences of each ID once, regardless of repeats.
    pairs = np.arange(32768)[:,None]*10000+records[:32768]
    freq = np.bincount(np.unique(pairs)%10000,minlength=10000)
    eq(freq,features['counts'])
    eq(np.clip(np.log(32769/(freq+1)),.25,8).astype('f4'),features['prior'])
    top,usage,_ = audit360.lexical(records[:32768],queries[:32768],letters)
    eq(top,fields['mined'])
    eq(usage,fields['visits'])
    for i,z in enumerate(fields['Hard']):
        eq(z,top[i][top[i]!=i][:2])
    print('Matched 65,536 training-only hard negatives and random control',flush=True)


def cpu_key(weights,words):
    role = 'query' if words.shape[1]==96 else 'record'
    w = weights[role+'.project.weight']
    gate = 2./(1+np.exp(-weights[role+'.gate.weight'][:,0]))
    alpha = math.exp(weights[role+'.strength'].item())
    result = []
    for j in range(0,len(words),128):
        ids = words[j:j+128]
        features = weights['embedding.weight'][ids]
        prior = weights['prior'][ids]
        letters = weights['letters'][ids]
        a = np.einsum('ijk,ij->ik',features,prior**2*letters*gate[ids])
        following = np.concatenate((features[:,1:,-1:],features[:,1:,:-1]),axis=-1)
        both = features[:,:-1]*following
        score = prior[:,:-1]*prior[:,1:]*(letters[:,:-1]|letters[:,1:])
        h = a+alpha*np.einsum('ijk,ij->ik',both,score)
        result.append(h+(w @ h.T).T)
    return audit365.normalize(np.vstack(result))


def compare_key(weights,words,stored):
    assert stored.shape==(len(words),128) and stored.dtype==np.float16
    ref = cpu_key(weights,words)
    actual = audit365.normalize(stored)
    sim = (ref*actual).sum(-1)
    assert sim.min()>.999999
    return actual


def check_rare(out,rows,questions,letters,fields):
    counts = {}
    for n in (2048,12288,16384):
        name = str(n)
        addresses = fields['bank_'+name]
        order = fields['query_'+name]
        best,used,info = audit360.lexical(rows[addresses],questions[order],letters)
        stored = arrays(out/('rare-'+name+'.npz'))
        for k,v in zip(('final','used','info'),(best,used,info),strict=True):
            eq(v,stored[k])
        counts[name] = answers(best,fields,n)
    return counts


def answers(best,fields,n):
    order = fields['query_'+str(n)]
    bank = fields['bank_'+str(n)]
    positions = bank[best]==order[:,None]
    assert positions.shape==(2048,4)
    return dict(first=positions[:,0].sum(),found=positions.any(1).sum())


def milestone(out,tag,w,x,q,packet,tree):
    stored = arrays(out/('dev-'+tag+'.npz'))
    p = compare_key(w,x,stored['p'])
    query = compare_key(w,q,stored['q'])
    counts = {}
    for n in (2048,16384):
        name = str(n)
        keys = p[packet['bank_'+name]]
        questions = query[packet['query_'+name]]
        best = audit365.all_scores(keys,questions)
        eq(best,arrays(out/('rank-'+tag+'-'+name+'.npz'))['final'])
        counts[name] = answers(best,packet,n)
    if tree:
        raw = arrays(out/('tree-'+tag+'.npz'))
        details = {k:v[None] for k,v in raw.items()}
        best = audit365.floating(details,p[packet['bank_12288']],query[packet['query_12288']],0)
        eq(best,raw['final'])
        counts['12288'] = answers(best,packet,12288)
    return counts


def coverage(final,y,yes):
    found = final.reshape(-1,4)[yes]==y[yes,None]
    return dict(first=found[:,0].sum(),found=found.any(1).sum())


def report_check(out,p,weights):
    src = p[360]
    original = arrays(src/'panel.npz')
    active = original['active'][256:]
    records = np.vstack((active[:,:64],original['fill'][256:]))
    questions = active[:,160:256]
    rng = np.random.default_rng(3605)
    audit360.assignment(arrays(src/'bank-6144.npz'),6144,rng)
    plan = arrays(src/'bank-24576.npz')
    y,yes,no = audit360.assignment(plan,24576,rng)
    order = plan['query'].ravel()
    search,final = {},{}
    for k in ARMS:
        z = arrays(out/('report-'+k+'.npz'))
        bank = compare_key(weights[k],records,z['keys'])
        q = compare_key(weights[k],questions[order],z['q']).reshape(2,1536,128)
        for j,ix in enumerate(plan['bank']):
            eq(audit365.floating(z,bank[ix],q[j],j),z['final'][j])
            eq(audit365.all_scores(bank[ix],q[j]),z['scan'][j])
        final[k] = z['final'].reshape(-1,4)
        search[k] = {name:coverage(z[role],y,yes) for name,role in [('tree','final'),('scan','scan')]}
    spend = bool(search['Hard']['tree']['found']>387)
    result = dict(search=search,read=spend,decision='negative')
    if not spend:
        assert not list(out.glob('read-*.npz')) and not list(out.glob('choice-*.npz'))
        return result
    stored = arrays(src/'references.npz')
    refs = dict(suffix=stored['suffix'],full=stored['full'],located=stored['located-96'])
    reference = arrays(src/'trace-96-24576.npz')['reference']
    methods,hits,cost = {},{},{}
    for k in ('Hard','Random','Rare'):
        if k=='Rare':
            choice = arrays(src/'choice-96-24576-Rare.npz')
            read = arrays(src/'read-96-24576-Rare.npz')
            final[k] = choice['final'].reshape(-1,4)
        else:
            choice = arrays(out/('choice-'+k+'.npz'))
            read = arrays(out/('read-'+k+'.npz'))
            eq(choice['reference'],reference)
            eq(choice['final'].reshape(-1,4),final[k])
        rank,use = refusal(choice['observed'],reference,24576,choice)
        match = final[k]==y[:,None]
        found = match.sum(1)
        hits[k] = found[yes]
        assert not found[no].any() and found.max()<=1
        priced = match[np.arange(len(y)),rank]
        guard = refs['suffix'][order].copy()
        guard[use] = read['priced'][use]
        eq(guard,read['guard'])
        cost[k] = guard
        methods[k] = {}
        for label,ix in [('present',yes),('absent',no)]:
            methods[k][label] = dict(found=found[ix].sum(),before=match[ix,0].sum(),after=priced[ix].sum(),
                opened=use[ix].sum(),correct=(priced[ix]&use[ix]).sum(),evidence=choice['gain'][ix].mean(),
                First=read['first'][ix].mean(),Price=read['priced'][ix].mean(),Guard=guard[ix].mean())
    assert hits['Rare'].sum()==387
    diff = lambda a,b:audit360.interval((a-b).mean(1))
    h = cost['Hard'][yes]
    e = dict(coverage=audit360.interval(hits['Hard']-hits['Rare']),saved=diff(refs['suffix'],h),
             help=diff(cost['Rare'][yes],h),harm=diff(cost['Hard'][no],refs['suffix']),
             random=diff(cost['Random'][yes],h),random_coverage=audit360.interval(hits['Hard']-hits['Random']))
    decision = audit360.state(dict(**e,over_grouped=e['help']))
    result.update(methods=methods,effects=e,decision=decision,refs={k:v.mean() for k,v in refs.items()})
    return result


def main(out,data,cache):
    import torch
    p = source(out,data,cache)
    saved = load(out/'verified.json')
    assert saved==load(out/'scores.json') and saved['setup']==digest(out/'setup.json')
    cfg = load(out/'setup.json')
    assert cfg['spec_sha256']==digest(panel.SPEC) and cfg['source']==digest(out/'source.json')
    assert cfg['pins']==panel.PINS and cfg['pilot']==load(p[360]/'setup.json')['pilot']
    assert cfg['reader']==load(p[360]/'setup.json')['frozen'][0]
    spec = load(panel.SPEC)
    for rule,r in zip(spec['input']+spec['control']+spec['measurement'],cfg['observations'],strict=True):
        assert rule['group']==r['group'] and rule['metric']==r['metric']=='errors'
        assert rule['limit']==r['value']==0 and r['count']>=rule['min_count']
    for k,h in cfg['code'].items():
        assert digest(panel.HERE/(k+'.py'))==h
    for k,h in saved['raw'].items():
        assert digest(out/(k+'.npz'))==h
    packet,inputs = [arrays(out/(k+'.npz')) for k in ('panel','fit-inputs')]
    rebuild(out,p,packet,inputs)
    rng = np.random.default_rng(3706)
    for row in inputs['steps'].reshape(16,-1):
        eq(row,rng.permutation(32768))
    expected = [(.003*(t+1)/128 if t<128 else .00165+.00135*math.cos((t-128)*math.pi/3967))
                for t in range(4096)]
    np.testing.assert_allclose(inputs['rates'],expected,atol=1e-15,rtol=0)
    train = saved['training']
    assert digest(out/'updates.npz')==train['updates']
    trajectory = arrays(out/'updates.npz')
    dx = np.concatenate((packet['dev'][:,:64],packet['fill']))
    dq = packet['dev'][:,160:256]
    summaries = dict(Rare=check_rare(out,dx,dq,inputs['letters'],packet))
    steps = train['steps']
    assert steps in (1024,4096)
    for k in ARMS:
        values = trajectory[k]
        assert values.shape==(steps,3) and np.isfinite(values).all()
        assert values.min()>=0 and values[:,1].max()<=1 and values[:,2].max()>0
    current = {}
    for step in (0,256,1024,4096):
        if step>steps:
            break
        for k in ARMS:
            tag = k+'-'+str(step)
            path = out/(tag+'.pt')
            assert digest(path)==train['hashes'][tag]
            w = {name:t.numpy() for name,t in torch.load(path,map_location='cpu',weights_only=True).items()}
            eq(w['letters'],inputs['letters'])
            eq(w['prior'],inputs['prior'])
            assert all(np.isfinite(v).all() for v in w.values())
            if step==0 and k=='Random':
                for name,v in w.items():
                    eq(v,current['Hard'][name])
            if step==256:
                assert not np.array_equal(w['embedding.weight'],current[k]['embedding.weight'])
            current[k] = w
            summaries[tag] = milestone(out,tag,w,dx,dq,packet,step==steps)
            print('CPU agreed with model outputs and rankings',tag,flush=True)
    equal_summary(train['development'],summaries)
    early = 2*max(summaries[k+'-1024']['16384']['found'] for k in ARMS)<summaries['Rare']['16384']['found']
    assert steps==(1024 if early else 4096)
    proceed = not early and all(10*summaries['Hard-4096'][n]['found']>=9*summaries['Rare'][n]['found']
                                 for n in ('16384','12288'))
    assert proceed==train['admit']==('report' in saved)
    if proceed:
        report = report_check(out,p,current)
        equal_summary(saved['report'],report)
        assert report['decision']==saved['decision']
    else:
        assert not list(out.glob('report-*.npz')) and not list(out.glob('read-*.npz'))
        assert saved['decision']=='negative'
    print('CPU decision',saved['decision'],'report allowed',proceed,flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    main(*map(Path,sys.argv[1:]))
