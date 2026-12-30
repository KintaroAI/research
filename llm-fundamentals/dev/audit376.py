"""F376. Independent CPU audit for the held-out story bank and all search widths."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import re
import sys

import numpy as np
from tokenizers import Tokenizer

import audit360
import audit365
import audit370
from audit257 import digest,load
from audit311 import overlap
from audit325 import canonical,equal_summary,overlap_doc
from audit329 import arrays
from audit333 import prior_rows_from_open
from audit352 import refusal
from story_corpus import BASE
import width_panel as panel

eq = np.testing.assert_array_equal
SPEC = panel.SPEC
BUDGET = {'W16':[318,48],'W64':[1022,192],'W128':[1790,384],'Scan':[0,24576]}


def source(out,data,cache):
    p,_,_,_ = panel.archives(data,cache)
    info = load(out/'source.json')
    assert digest(SPEC)==info['spec'] and info['f370']==panel.F370
    assert info['code']==panel.code() and digest(out/'rows.json')==info['rows']
    assert digest(out/'panel.npz')==info['panel']
    return p


def qualify(out,p):
    rows = load(out/'rows.json')
    packet = arrays(out/'panel.npz')
    assert packet['active'].shape==(4096,288) and packet['fill'].shape==(22912,64)
    docs = {r['doc'] for group in rows.values() for r in group}
    assert len(docs)==27008 and docs.isdisjoint(prior_rows_from_open(p))
    for i in (360,370):
        assert docs.isdisjoint(r['doc'] for group in load(p[i]/'rows.json').values() for r in group)
    files = load(p[235]/'setup.json')['selection']
    hashes = {**files['excluded'],**files['shards']}
    jobs = [(k,hashes[k],docs) for k in (f'data{i:02d}.json' for i in (*range(47),49))]
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
        assert sum(pool.map(overlap_doc,jobs))==0
    print('Checked 27,008 canonical stories, none previously reserved',flush=True)
    assert digest(BASE/'data47.json')==hashes['data47.json']
    source_rows = load(BASE/'data47.json')
    tok = Tokenizer.from_file(str(p[257]/'tokenizer.json'))
    pieces = [bytes.fromhex(s) for s in load(p[257]/'pieces.json')]
    rng = np.random.default_rng(3763)
    for k in ('active','fill'):
        indices = [row['index'] for row in rows[k]]
        eq(indices,np.array(sorted(indices))[rng.permutation(len(indices))])
        for row,record in zip(rows[k],packet[k],strict=True):
            assert row['shard']=='data47.json'
            story = source_rows[row['index']]['story'].strip()
            assert canonical(story)==row['doc']
            ids = tok.encode(story,add_special_tokens=False).ids
            start = row['offset']
            assert len(ids)>=194 and 0<start and start+len(record)<len(ids)
            eq(ids[start:start+len(record)],record)
            raw = b''.join(pieces[t] for t in record)
            assert not re.search(rb'\n[ \r\t]*\n',raw)
            assert b''.join(pieces[t] for t in ids)==story.encode()
    active = packet['active']
    texts = np.vstack((active[:,:64],active[:,64:128],active[:,96:160],packet['fill']))
    train = np.memmap(p[257]/'train.bin',mode='r',dtype='<u2')
    for x in (texts,active[:,160:256].copy(),active[:,160:].copy()):
        assert len(set(map(bytes,x)))==len(x) and not overlap(train,x).any()
    print('Rebuilt selected token windows, no complete F257 training matches',flush=True)
    return dict(docs=len(docs),text=len(texts),query=len(active),train=len(train))


def assignment(plan):
    rng = np.random.default_rng(3765)
    y = []
    for j in range(2):
        bank = rng.permutation(np.r_[np.arange(1920)+1920*j,np.arange(3840,26496)])
        questions = rng.permutation(3840)
        eq(bank,plan['bank'][j])
        eq(questions,plan['query'][j])
        lookup = {v:i for i,v in enumerate(bank)}
        y.extend(lookup.get(k,-1) for k in questions)
    y = np.asarray(y)
    order = plan['query'].ravel()
    yes,no = [np.flatnonzero(mask)[np.argsort(order[mask])] for mask in (y>=0,y<0)]
    eq(order[yes],np.arange(3840))
    eq(order[no],np.arange(3840))
    return y,yes,no


def branch(z,tag,bank,q,j):
    addresses = z['layout'][j]
    node = z['summary'][j]
    n,width = len(bank),int(tag[1:])
    levels = (n//3).bit_length()-1
    eq(np.sort(addresses.ravel()),np.arange(n))
    assert node.shape==(2*n//3-2,128) and node.dtype==np.float16
    trace = z[tag+'-path'][j]
    leaf = z[tag+'-leaf'][j]
    assert [trace.shape[1],leaf.shape[1]]==BUDGET[tag]
    live = np.ones((len(q),1),dtype='i4')
    offset = 0
    for level in range(1,levels+1):
        count = 1<<level
        summary = audit365.normalize(bank[addresses.ravel()].reshape(count,-1,128).sum(1))
        np.testing.assert_allclose(node[count-2:2*count-2],summary,rtol=0,atol=.00025)
        children = np.repeat(2*live,2,axis=1)
        children[:,1::2] += 1
        end = offset+children.shape[1]
        eq(children,trace[:,offset:end])
        offset = end
        scores = np.empty(children.shape)
        for i in range(0,len(q),32):
            ix = slice(i,i+32)
            scores[ix] = (q[ix,None,:]*node[children[ix]-2]).sum(-1)
        live = np.take_along_axis(children,np.argsort(-scores,axis=1,kind='stable')[:,:width],axis=1)
    assert offset==trace.shape[1]
    eq(leaf,addresses[live-(1<<levels)].reshape(len(q),-1))
    ranked = []
    for i in range(0,len(q),32):
        ix = slice(i,i+32)
        rows = np.sort(leaf[ix],axis=-1)
        assert np.diff(rows,axis=1).min()>0
        sim = (q[ix,None,:]*bank[rows]).sum(-1)
        order = np.argsort(-sim,axis=1,kind='stable')[:,:4]
        ranked.append(np.take_along_axis(rows,order,axis=1))
    return np.vstack(ranked)


def rankings(out,p,plan,z):
    import torch
    state = torch.load(p[370]/'Random-4096.pt',weights_only=True,map_location='cpu')
    weight = {k:v.numpy() for k,v in state.items()}
    packet = arrays(out/'panel.npz')
    a = packet['active'][256:]
    texts = np.vstack((a[:,:64],packet['fill'][256:]))
    queries = a[plan['query'].ravel(),160:256]
    letters = [re.search(rb'[A-Za-z]',bytes.fromhex(t)) is not None for t in load(p[257]/'pieces.json')]
    eq(letters,weight['letters'])
    keys = audit370.compare_key(weight,texts,z['keys'])
    ask = audit370.compare_key(weight,queries,z['q'])
    rank = {k:[] for k in (*BUDGET,'Rare')}
    for j,bank in enumerate(plan['bank']):
        sl = slice(3840*j,3840*(j+1))
        rare,used,info = audit360.lexical(texts[bank],queries[sl],letters)
        eq(z['used'][j],used)
        eq(z['info'][j],info)
        rank['Rare'].append(rare)
        rank['Scan'].append(audit365.all_scores(keys[bank],ask[sl]))
        for k in ('W16','W64','W128'):
            rank[k].append(branch(z,k,keys[bank],ask[sl],j))
        print('Independent paths and lexical ranking agreed on bank',j,flush=True)
    return {k:np.vstack(v) for k,v in rank.items()}


def paired(x):
    indices = np.random.default_rng(3766).integers(len(x),size=(5000,len(x)))
    draws = x[indices].mean(1)
    return dict(estimate=x.mean(),ci95=np.percentile(draws,[2.5,97.5]))


def comparison(a,b):
    return dict(coverage=paired(a['hit']-b['hit']),guarded=paired(b['cost']-a['cost']))


def levels(a,b):
    # Partition questions by both outcomes using two binary digits.
    state = 2*a['hit']+b['hit']
    out = {}
    for code,key in enumerate(('neither','lost','added','kept')):
        pick = np.flatnonzero(state==code)
        out[key] = dict(n=len(pick),new=a['correct'][pick].sum(),old=b['correct'][pick].sum(),
                        saved=(b['cost'][pick].sum()-a['cost'][pick].sum())/len(state))
    return out


def check_result(out,y,yes,no,ranks,order,z):
    refs = arrays(out/'references.npz')
    short = refs['suffix']
    methods,rows,changes,effects = {},{},{},{}
    for k,rank in ranks.items():
        stored = arrays(out/('choice-'+k+'.npz'))
        eq(stored['final'].reshape(-1,4),rank)
        chosen,accepted = refusal(stored['observed'],z['reference'],24576,stored)
        hit = (rank==y[:,None]).sum(1)
        assert hit.max()<=1 and not hit[no].any()
        first = rank[:,0]==y
        priced = rank[np.arange(len(y)),chosen]==y
        right = priced&accepted
        rd = arrays(out/('read-'+k+'.npz'))
        assert all(v.shape==(7680,32) and np.isfinite(v).all() and v.min()>=0 for v in rd.values())
        direct = rd['priced'].copy()
        direct[~accepted] = short[order[~accepted]]
        eq(rd['guard'],direct)
        rows[k] = dict(hit=hit[yes],correct=right[yes],cost=direct[yes].mean(1))
        methods[k] = {}
        for name,ix in [('present',yes),('absent',no)]:
            methods[k][name] = dict(found=hit[ix].sum(),before=first[ix].sum(),after=priced[ix].sum(),
                    opened=accepted[ix].sum(),correct=right[ix].sum(),evidence=stored['gain'][ix].mean(),
                    First=rd['first'][ix].mean(),Price=rd['priced'][ix].mean(),Guard=direct[ix].mean())
        if k.startswith('W'):
            leaf = z[k+'-leaf'].reshape(len(y),-1)
            methods[k]['leaves'] = (leaf==y[:,None]).sum()
        effects[k] = dict(saved=paired((short-direct[yes]).mean(1)),harm=paired((direct[no]-short).mean(1)))
    for k in BUDGET:
        effects[k].update(comparison(rows[k],rows['Rare']))
        changes[k+'-Rare'] = levels(rows[k],rows['Rare'])
        if k.startswith('W'):
            changes[k+'-Scan'] = levels(rows[k],rows['Scan'])
    effects['W64-W16'] = comparison(rows['W64'],rows['W16'])
    effects['Scan-W64'] = comparison(rows['Scan'],rows['W64'])
    changes['W64-W16'] = levels(rows['W64'],rows['W16'])
    usage = z['used'].reshape(-1,5)
    scores = usage[:,3]+usage[:,4]
    cost = dict(index=BUDGET,lexical=z['info'],visits=usage[:,2].mean(),maximum=usage[:,2].max(),
                scored=scores.mean(),high=scores.max(),fills=np.count_nonzero(usage[:,4]))
    primary = effects['W64']
    decision = audit360.state(dict(**primary,over_grouped=primary['guarded']))
    return dict(methods=methods,effects=effects,change=changes,decision=decision,
                refs={k:x.mean() for k,x in refs.items()},costs=cost)


def main(out,data,cache):
    p = source(out,data,cache)
    result = load(out/'verified.json')
    assert result==load(out/'scores.json') and digest(out/'setup.json')==result.pop('setup')
    cfg = load(out/'setup.json')
    assert cfg['source']==digest(out/'source.json') and cfg['spec_sha256']==digest(SPEC)
    assert cfg['f370']==panel.F370 and cfg['frozen'][0]==load(p[370]/'setup.json')['reader']
    gates = load(SPEC)
    for gate,item in zip(gates['input']+gates['control']+gates['measurement'],cfg['observations'],strict=True):
        assert gate['group']==item['group'] and gate['metric']==item['metric']=='errors'
        assert gate['limit']==item['value']==0 and item['count']>=gate['min_count']
    for k in ('full','located'):
        assert cfg['pilot']['suffix']-cfg['pilot'][k]>=.02
    for key,sha in cfg['code'].items():
        assert digest(panel.HERE/(key+'.py'))==sha
    for key,sha in result.pop('raw').items():
        assert digest(out/(key+'.npz'))==sha
    assert qualify(out,p)==cfg['qualification']
    plan = arrays(out/'bank.npz')
    y,yes,no = assignment(plan)
    trace = arrays(out/'trace.npz')
    ranks = rankings(out,p,plan,trace)
    timing = load(out/'timings.json')
    for k in ranks:
        t = timing[k]
        assert min(t.values())>0 and np.isfinite(list(t.values())).all()
        total = sum(v for name,v in t.items() if name!='total' and not name.startswith('control-'))
        assert abs(total-t['total'])<1.e-10
    recounted = check_result(out,y,yes,no,ranks,plan['query'].ravel(),trace)
    equal_summary(result,recounted)
    print('Independent CPU decision',recounted['decision'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    main(*map(Path,sys.argv[1:]))
