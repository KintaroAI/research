"""F360. Independent CPU checks of source intervals, sparse and tree paths, and gain."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import math
import multiprocessing as mp
from pathlib import Path
import re
import sys

import numpy as np
from tokenizers import Tokenizer

from audit257 import digest, load
from audit311 import overlap
from audit325 import prior_rows, canonical, overlap_doc, equal_summary
from audit329 import arrays
from audit333 import prior_rows_from_open
from audit352 import refusal
from longrecall_panel import SPEC, HERE
from story_corpus import BASE
from wordindex_panel import paths

eq = np.testing.assert_array_equal
F352 = '0f7df298d8545a9916bfd51e1e5d85ed8079b9503fe811cc3b59ed1883a8cae1'
METHODS = ('Grouped','Rare','Mixed')


def bound(data):
    src = data/'exp_00352/001_storybank'
    assert digest(src/'verified.json') == F352
    result = load(src/'verified.json')
    assert result == load(src/'scores.json') and result['setup'] == digest(src/'setup.json')
    cfg = load(src/'setup.json')
    for key,h in cfg['code'].items():
        assert digest(HERE/(key+'.py')) == h
    for name,h in result['raw'].items():
        assert digest(src/(name+'.npz')) == h
    return cfg


def qualify(out,data):
    prior = bound(data)
    p = paths(data)
    prior_rows(data)
    src = load(out/'source.json')
    assert src['spec'] == digest(SPEC) and load(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    for name,h in src['code'].items():
        assert digest(HERE/(name+'.py')) == h
    assert digest(out/'rows.json') == src['rows'] and digest(out/'panel.npz') == src['panel']
    rows = load(out/'rows.json')
    packet = arrays(out/'panel.npz')
    cfg = load(p[257]/'setup.json')
    assert digest(p[257]/'verified.json') == prior['f257']
    for name,h in cfg['artifacts'].items():
        assert digest(p[257]/name) == h
    stats = load(p[257]/'verified.json')
    assert digest(p[257]/'train.bin') == stats['splits']['train']['sha']
    train = np.memmap(p[257]/'train.bin',mode='r',dtype='<u2')
    docs = {r['doc'] for seq in rows.values() for r in seq}
    assert len(docs) == 25856 and docs.isdisjoint(prior_rows_from_open(p))
    assert set(rows) == set(packet) == {'active','fill'}
    assert packet['active'].shape == (1792,288) and packet['fill'].shape == (24064,64)
    shards = load(p[235]/'setup.json')['selection']
    names = {**shards['excluded'],**shards['shards']}
    jobs = [(k,names[k],docs) for k in (f'data{i:02d}.json' for i in (*range(46),49))]
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
        assert sum(pool.map(overlap_doc,jobs)) == 0
    print('No duplicate or reserved documents among',len(docs),flush=True)
    tok = Tokenizer.from_file(str(p[257]/'tokenizer.json'))
    pieces = [bytes.fromhex(t) for t in load(p[257]/'pieces.json')]
    raw = defaultdict(list)
    rng = np.random.default_rng(3603)
    for k in ('active','fill'):
        assert len(rows[k]) == len(packet[k])
        keys = [(r['shard'],r['index']) for r in rows[k]]
        ordered = sorted(keys)
        assert [ordered[i] for i in rng.permutation(len(keys))] == keys
        for i,r in enumerate(rows[k]):
            raw[r['shard']].append((r,packet[k][i],k))
    for name,items in raw.items():
        assert name in ('data46.json','data47.json','data48.json') and digest(BASE/name) == names[name]
        stories = load(BASE/name)
        for r,x,k in items:
            story = stories[r['index']]['story'].strip()
            assert canonical(story) == r['doc']
            ids = tok.encode(story,add_special_tokens=False).ids
            start = r['offset']
            assert len(ids) >= 194 and start>0 and start+len(x) < len(ids)
            eq(x,ids[start:start+len(x)])
            assert not re.search(rb'\n[ \r\t]*\n',b''.join(pieces[t] for t in x))
            offsets = [0,64] if k == 'fill' else [0,64,96,128,160,256,288]
            cuts = [0]+[start+i for i in offsets]+[len(ids)]
            parts = [b''.join(pieces[t] for t in ids[a:b]) for a,b in zip(cuts,cuts[1:])]
            assert all(parts) and b''.join(parts) == story.encode()
        del stories
    active = packet['active']
    records = np.vstack([active[:,:64],active[:,64:128],active[:,96:160],packet['fill']])
    for group in (records,active[:,160:256].copy()):
        assert len(set(map(bytes,group))) == len(group)
        assert not overlap(train,group).any()
    print('No training match for either query plus targets or any complete query or record',flush=True)
    return dict(documents=len(docs),records=len(records),queries=len(active),train=len(train))


def lexical(records,queries,letters):
    """Independent inverted lists from all matched IDs with frequency before truncation."""
    def keys(row):
        y = set()
        last = None
        for v in map(int,row):
            if letters[v]:
                y.add(v)
            if last is not None and (letters[last] or letters[v]):
                y.add((last+1)*10000+v)
            last = v
        return y

    count = len(records)
    cap = math.ceil(math.log2(count))
    features = [keys(r) for r in records]
    posting = defaultdict(list)
    for j,doc in enumerate(features):
        for event in doc:
            posting[event].append(j)
    info = (len(posting),sum(min(cap,len(t)) for t in posting.values()),sum(map(len,posting.values())))
    result = []
    visits = []
    for query in queries:
        events = keys(query)
        ordered = sorted((len(posting[t]),t) for t in events if t in posting)
        kept = ordered[:16]
        accessed = [i for _,key in kept for i in posting[key][:cap]]
        assert len(accessed) <= 16*cap
        distinct = set(accessed)
        total = len(distinct)
        j = 0
        while len(distinct) < 4:
            distinct.add(j)
            j += 1
        ranking = []
        for i in distinct:
            value = math.fsum(math.log2((count+1)/(1+len(posting[t]))) for t in features[i] & events)
            ranking.append((-value,i))
        result.append([i for _,i in sorted(ranking)[:4]])
        visits.append((len(events),len(kept),len(accessed),total,len(distinct)-total))
    return np.asarray(result),np.asarray(visits),np.asarray(info)


def check_tree(z,bank,queries,j):
    n = len(bank)
    depth = int(math.log2(n//3))
    layout = z['layout'][j]
    ordered = layout.ravel()
    eq(np.sort(ordered),np.arange(n))
    node = z['summary'][j]
    visits = z['path'][j]
    assert node.shape == (2*(1<<depth)-2,384)
    assert visits.shape == (len(queries),254 if n==6144 else 318)
    live = np.ones((len(queries),1),dtype='i4')
    offset = 0
    for d in range(1,depth+1):
        count = 1<<d
        # Compare parent vectors to direct sums over the complete leaf population.
        whole = bank[ordered].reshape(count,-1,384).sum(1)
        norm = np.linalg.norm(whole,axis=1,keepdims=True)
        np.testing.assert_allclose(node[count-2:2*count-2],whole/np.where(norm==0,1,norm),
                                   atol=.00013,rtol=0)
        kids = np.repeat(live*2,2,axis=1)
        kids[:,1::2] += 1
        eq(visits[:,offset:offset+kids.shape[1]],kids)
        offset += kids.shape[1]
        scores = np.empty(kids.shape)
        for i in range(0,len(kids),64):
            part = slice(i,i+64)
            scores[part] = (queries[part,None,:]*node[kids[part]-2]).sum(-1)
        live = np.take_along_axis(kids,np.argsort(-scores,axis=1,kind='stable')[:,:16],axis=1)
    assert offset == visits.shape[1]
    leaf = layout[live-(1<<depth)].reshape(len(queries),48)
    eq(leaf,z['leaf'][j])
    leaf.sort(axis=1)
    output = []
    for i in range(0,len(leaf),64):
        part = slice(i,i+64)
        agree = (bank[leaf[part]]==queries[part,None,:]).sum(2)
        rank = np.argsort(-agree,axis=1,kind='stable')[:,:4]
        output.append(np.take_along_axis(leaf[part],rank,axis=1))
    return np.vstack(output)


def directions(packet,means,key):
    source = packet['wire' if key=='p' else 'query']
    bits = packet['bits' if key=='p' else 'qs']
    c = means[key+'val'].view('<f2').mean(0,dtype='f8')
    projection = np.random.default_rng(3252).standard_normal((512,384),dtype='f4').astype('f8')
    v = source.view('<f2').reshape(len(bits),-1,512)
    output = []
    for i in range(0,len(v),1024):
        center = v[i:i+1024].astype('f8').mean(1)-c
        unit = center/np.sqrt((center*center).sum(1,keepdims=True))
        sig = (projection.T @ unit.T).T >= 0
        output.append(2.*sig-1.)
        eq(np.packbits(sig,axis=1),bits[i:i+1024])
    return np.vstack(output)


def assignment(plan,n,rng):
    labels = []
    for i in range(2):
        group = np.arange(i*768,(i+1)*768)
        rest = np.arange(1536,n+768)
        bank = rng.permutation(np.concatenate((group,rest)))
        ask = rng.permutation(1536)
        eq(bank,plan['bank'][i])
        eq(ask,plan['query'][i])
        address = {key:j for j,key in enumerate(bank)}
        labels.extend(address.get(v,-1) for v in ask)
    y = np.asarray(labels)
    query = plan['query'].ravel()
    a,b = (np.flatnonzero(mask) for mask in (y>=0,y<0))
    yes,no = (pos[np.argsort(query[pos])] for pos in (a,b))
    eq(query[yes],np.arange(1536))
    eq(query[no],np.arange(1536))
    return y,yes,no


def rankings(z,plan,records,questions,pk,qk,letters):
    out = {k:[] for k in METHODS}
    for j,(bank,ask) in enumerate(zip(plan['bank'],plan['query'],strict=True)):
        rare,used,info = lexical(records[bank],questions[ask],letters)
        eq(info,z['info'][j])
        eq(used,z['used'][j])
        grouped = check_tree(z,pk[bank],qk[j],j)
        mixed = []
        for pair in np.stack([grouped,rare],axis=-1).reshape(len(ask),8):
            unique = []
            for key in pair:
                if key not in unique:
                    unique.append(key)
            mixed.append(unique[:4])
        out['Grouped'].append(grouped)
        out['Rare'].append(rare)
        out['Mixed'].append(np.asarray(mixed))
    return {k:np.stack(v) for k,v in out.items()}


def interval(values):
    rng = np.random.default_rng(3606)
    draw = rng.integers(1536,size=(5000,1536))
    sample = values[draw].mean(1)
    return dict(estimate=values.mean(),ci95=np.percentile(sample,[2.5,97.5]))


def state(effects):
    point,passed = True,True
    for k in ('coverage','saved','over_grouped','harm'):
        result = effects[k]
        value = result['estimate']
        if k == 'harm':
            point &= value < .005
            passed &= result['ci95'][1] < .005
        else:
            point &= value >= .005 if k=='saved' else value>0
            passed &= result['ci95'][0]>0
    return ('success' if passed else 'inconclusive') if point else 'negative'


def recount(out,n,tag,plan,labels,ranks,z,refs):
    y,yes,no = labels
    q = plan['query'].ravel()
    short = refs['suffix']
    table,methods = {},{}
    for k in METHODS:
        choice = arrays(out/('choice-'+tag+'-'+k+'.npz'))
        eq(choice['final'],ranks[k])
        act,accept = refusal(choice['observed'],z['reference'],n,choice)
        addr = ranks[k].reshape(-1,4)
        found = (addr==y[:,None]).sum(1)
        assert not found[no].any() and found.max() <= 1
        first = addr[:,0]==y
        after = addr[np.arange(len(y)),act]==y
        costs = arrays(out/('read-'+tag+'-'+k+'.npz'))
        assert all(np.isfinite(v).all() and v.min()>=0 and v.shape==(3072,32) for v in costs.values())
        use = costs['priced'].copy()
        use[~accept] = short[q[~accept]]
        eq(use,costs['guard'])
        table[k] = found[yes],use[yes],use[no]
        stats = {}
        for name,pos in [('present',yes),('absent',no)]:
            stats[name] = dict(found=found[pos].sum(),before=first[pos].sum(),after=after[pos].sum(),
                               opened=accept[pos].sum(),correct=(accept[pos]&after[pos]).sum(),
                               evidence=choice['gain'][pos].mean(),First=costs['first'][pos].mean(),
                               Price=costs['priced'][pos].mean(),Guard=costs['guard'][pos].mean())
        methods[k] = stats
    a,b,c = [table[k] for k in METHODS]
    effects = dict(coverage=interval(c[0]-a[0]),saved=interval((short-c[1]).mean(1)),
                   over_grouped=interval((a[1]-c[1]).mean(1)),harm=interval((c[2]-short).mean(1)),
                   over_rare=interval((b[1]-c[1]).mean(1)),grouped_saved=interval((short-a[1]).mean(1)),
                   rare_saved=interval((short-b[1]).mean(1)),grouped_harm=interval((a[2]-short).mean(1)),
                   rare_harm=interval((b[2]-short).mean(1)))
    usage = z['used'].reshape(-1,5)
    work = dict(internal=254 if n==6144 else 318,leaves=48,info=z['info'],mean=usage.mean(0),
                high=usage.max(0),scored=usage[:,3:].sum(1).mean(),peak=usage[:,3:].sum(1).max(),
                fill=(usage[:,4]>0).sum())
    return dict(methods=methods,references={k:v.mean() for k,v in refs.items()},
                work=work,effects=effects,decision=state(effects))


def main(out,data,cache):
    scores = load(out/'verified.json')
    assert scores == load(out/'scores.json') and scores['setup'] == digest(out/'setup.json')
    cfg = load(out/'setup.json')
    assert cfg['f352'] == F352 and cfg['spec_sha256'] == digest(SPEC)
    assert cfg['source'] == digest(out/'source.json')
    for name,h in cfg['code'].items():
        assert digest(HERE/(name+'.py')) == h
    for k,h in scores['raw'].items():
        assert digest(out/(k+'.npz')) == h
    gates = load(SPEC)
    for gate,row in zip(gates['input']+gates['control']+gates['measurement'],cfg['observations'],strict=True):
        assert gate['group']==row['group'] and gate['metric']==row['metric']=='errors'
        assert gate['limit']==row['value']==0 and row['count']>=gate['min_count']
    for name,value in cfg['pilot'].items():
        if name != 'suffix':
            assert cfg['pilot']['suffix']-value>=.02
    assert qualify(out,data) == cfg['qualification']
    paths_ = paths(data)
    f = paths_[257]
    assert digest(cache/'manifest.json') == load(f/'setup.json')['manifest']
    letters = [re.search(rb'[A-Za-z]',bytes.fromhex(t)) is not None for t in load(f/'pieces.json')]
    panel = arrays(out/'panel.npz')
    active = panel['active'][256:]
    filler = panel['fill'][256:]
    question = active[:,160:256]
    means = arrays(paths_[301]/'key-Both.npz')
    fk = directions(arrays(out/'fill.npz'),means,'p')
    refs = arrays(out/'references.npz')
    plans,labels = {},{}
    rng = np.random.default_rng(3605)
    for n in (6144,24576):
        plans[n] = arrays(out/('bank-'+str(n)+'.npz'))
        labels[n] = assignment(plans[n],n,rng)
    timings = load(out/'timings.json')
    canonical = None
    for g in (0,32,96):
        keys = np.vstack((directions(arrays(out/('active-'+str(g)+'.npz')),means,'p'),fk))
        records = np.vstack((active[:,96-g:160-g],filler))
        reference = dict(suffix=refs['suffix'],full=refs['full'],located=refs['located-'+str(g)])
        for n in (6144,24576):
            tag = str(g)+'-'+str(n)
            z = arrays(out/('trace-'+tag+'.npz'))
            qk = directions(z,means,'q').reshape(2,-1,384)
            for bank,ids in enumerate(plans[n]['query']):
                pos = np.argsort(ids)
                vals = z['reference'].reshape(2,1536,-1)[bank,pos]
                if canonical is None:
                    canonical = vals,qk[bank,pos]
                eq(canonical[0],vals)
                eq(canonical[1],qk[bank,pos])
            output = rankings(z,plans[n],records,question,keys,qk,letters)
            for k in METHODS:
                values = timings[tag][k]
                assert min(values.values())>0 and np.isfinite(list(values.values())).all()
                total = sum(v for label,v in values.items() if not label.startswith('control-') and label!='total')
                assert abs(total-values['total'])<1e-10
            result = recount(out,n,tag,plans[n],labels[n],output,z,reference)
            equal_summary(scores['conditions'][tag],result)
            print('CPU matched',tag,result['decision'],flush=True)
    assert scores['decision']==scores['conditions']['96-24576']['decision']
    print('Primary',scores['decision'])


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 4
    main(*map(Path,sys.argv[1:]))
