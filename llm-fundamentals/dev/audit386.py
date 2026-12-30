"""F386. Audit the independent stories, budgets, calibrated rules and decisions."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import re
import sys

import numpy as np
from tokenizers import Tokenizer

import audit360
import audit376
import audit380
import audit370
from audit257 import digest,load
from audit311 import overlap
from audit325 import canonical,equal_summary,overlap_doc
from audit329 import arrays
from audit333 import prior_rows_from_open
from story_corpus import BASE
import confirm_panel as panel

eq = np.testing.assert_array_equal
SPEC = panel.SPEC
METHODS = {'Two':2,'Four':4,'Rare2':2,'Rare4':4,'Joint4':4,'Initial4':4}
near = audit380.near


def source(out,data,cache):
    p,_,_,_ = panel.archives(data,cache)
    info = load(out/'source.json')
    assert digest(SPEC)==info['spec'] and info['f383']==panel.F383
    assert info['code']==panel.code() and digest(out/'rows.json')==info['rows']
    assert digest(out/'panel.npz')==info['panel']
    return p


def qualify(out,p):
    rows = load(out/'rows.json')
    packet = arrays(out/'panel.npz')
    assert packet['active'].shape==(4096,288) and packet['fill'].shape==(22912,64)
    docs = {r['doc'] for group in rows.values() for r in group}
    assert len(docs)==27008 and docs.isdisjoint(prior_rows_from_open(p))
    for i in (360,370,376):
        assert docs.isdisjoint(r['doc'] for group in load(p[i]/'rows.json').values() for r in group)
    files = load(p[235]/'setup.json')['selection']
    hashes = {**files['excluded'],**files['shards']}
    jobs = [(k,hashes[k],docs) for k in (f'data{i:02d}.json' for i in (*range(48),49))]
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
        assert sum(pool.map(overlap_doc,jobs))==0
    print('Checked 27,008 canonical stories, none previously reserved',flush=True)
    assert digest(BASE/'data48.json')==hashes['data48.json']
    source_rows = load(BASE/'data48.json')
    tok = Tokenizer.from_file(str(p[257]/'tokenizer.json'))
    pieces = [bytes.fromhex(s) for s in load(p[257]/'pieces.json')]
    rng = np.random.default_rng(3863)
    for k in ('active','fill'):
        indices = [row['index'] for row in rows[k]]
        eq(indices,np.array(sorted(indices))[rng.permutation(len(indices))])
        for row,record in zip(rows[k],packet[k],strict=True):
            assert row['shard']=='data48.json'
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
    rng = np.random.default_rng(3865)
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


def price_inputs(cost,reference):
    rank = np.argsort(cost.sum(-1),axis=1,kind='stable')
    win,second = rank[:,0],rank[:,1]
    i = np.arange(len(win))
    selected = cost[i,win]
    gap = (cost[i,second]-selected).sum(1)
    g = (reference-selected[:,32:]).sum(1)
    return win,np.stack((g,gap),axis=1)


def apply(x,spec):
    beta = np.asarray(spec['beta'])
    standardized = (x-spec['mean'])/spec['sd']
    return beta[0]+(standardized*beta[1:]).sum(1)


def calibrated(p,cfg):
    saved = load(p[383]/'verified.json')['models']['3801']
    rules = cfg['rules']
    for k in ['Two','Four','Joint4','Initial4']:
        assert rules[k]==saved[k]
    rng = np.random.default_rng(3605)
    audit360.assignment(arrays(p[360]/'bank-6144.npz'),6144,rng)
    labels,yes,no = audit360.assignment(arrays(p[360]/'bank-24576.npz'),24576,rng)
    order = np.random.default_rng(3801).permutation(1536)
    train,cal = np.r_[yes[order[:1024]],no[order[:1024]]],no[order[1024:]]
    choices = arrays(p[360]/'choice-96-24576-Rare.npz')
    with np.load(p[360]/'trace-96-24576.npz') as f:
        reference = f['reference']
    for tag,n in [('Rare2',2),('Rare4',4)]:
        spec = rules[tag]
        rank,x = price_inputs(choices['observed'][:,:n],reference)
        picked = choices['final'].reshape(-1,4)[np.arange(len(labels)),rank]
        y = (picked==labels)[train].astype('f8')
        assert y.sum()==cfg['counts'][tag] and y.sum()>=100
        near(spec['mean'],x[train].mean(0))
        near(spec['sd'],x[train].std(0))
        errors = .5+.5*np.tanh(apply(x[train],spec)/2)-y
        grad = ((x[train]-spec['mean'])/spec['sd']*errors[:,None]).sum(0)+spec['beta'][1:]
        assert max(np.abs(grad).max(),abs(errors.sum()))<1.e-6
        scores = apply(x[cal],spec)
        threshold = sorted(scores,reverse=True)[25]
        near(threshold,spec['threshold'])
        assert int((scores>threshold).sum())==spec['open']<=25


def retrieval(out,p,plan,trace):
    fields = arrays(out/'panel.npz')
    x = fields['active'][256:]
    stored = np.vstack((x[:,:64],fields['fill'][256:]))
    query = x[plan['query'].ravel(),160:256]
    vectors = {}
    for k,step,a,b in [('Joint4',4096,'keys','q'),('Initial4',0,'initial','initial-q')]:
        model = audit380.load_keys(p,step)
        records = audit370.compare_key(model,stored,trace[a])
        q = audit370.compare_key(model,query,trace[b])
        vectors[k] = (records,q)
    letters = [re.search(rb'[a-zA-Z]',bytes.fromhex(x)) is not None for x in load(p[257]/'pieces.json')]
    primary = vectors['Joint4']
    for j,bank in enumerate(plan['bank']):
        part = slice(j*3840,(j+1)*3840)
        best,used,info = audit360.lexical(stored[bank],query[part],letters)
        eq(best,trace['rare'][j])
        eq(used,trace['used'][j])
        eq(info,trace['info'][j])
        top = audit376.branch(trace,'W64',primary[0][bank],primary[1][part],j)
        eq(top,trace['tree'][j])
        print('Independent tree and lexical rankings agreed',j,flush=True)
    return vectors


def interval(x):
    draw = np.random.default_rng(3866).integers(3840,size=(5000,3840))
    return dict(estimate=x.mean(),ci95=np.percentile(x[draw].mean(1),[2.5,97.5]))


def state(gains,harm,point):
    good = min(v['ci95'][0] for v in gains)>0 and harm['ci95'][1]<.005
    return ('success' if good else 'inconclusive') if point else 'negative'


def recount(out,plans,rules,trace,table,keys):
    labels,yes,no = table
    refs = arrays(out/'references.npz')
    reference = refs['suffix'][plans['query'].ravel()]
    methods,effects,savings,hits = {},{},{},{}
    all_choices = {k:arrays(out/('choice-'+k+'.npz')) for k in METHODS}
    m = np.arange(len(labels))
    for tag,n in METHODS.items():
        read_key = 'Four' if tag in keys else tag
        choice = all_choices[tag]
        costs = all_choices[read_key]['observed']
        assert costs.shape==(len(m),n,96)
        assert np.isfinite(costs).all() and costs.min()>=0
        rank,x = price_inputs(costs,trace['reference'])
        final = trace['rare' if tag.startswith('Rare') else 'tree'].reshape(len(m),4)
        assert np.diff(np.sort(final,axis=-1),axis=-1).min()>0
        if tag in keys:
            records,q = keys[tag]
            addr = plans['bank'][m[:,None]//3840,final]
            sim = (records[addr]*q[:,None,:]).sum(-1)
            score = sim[m,rank]
            other = sim[np.arange(4)[None,:]!=rank[:,None]].reshape(len(m),3)
            x = np.column_stack((x,score,score-other.max(1)))
        eq(choice['rank'],rank)
        near(choice['features'],x)
        score = apply(x,rules[tag])
        near(choice['score'],score)
        accept = score>rules[tag]['threshold']
        eq(accept,choice['accepted'])
        rd = arrays(out/('read-'+read_key+'.npz'))
        actual = rd['forced'].copy()
        actual[~accept] = reference[~accept]
        if tag not in keys:
            eq(actual,rd['direct'])
        hits[tag] = (final[:,:n]==labels[:,None]).sum(1)
        assert not hits[tag][no].any()
        correct = final[m,rank]==labels
        delta = (reference-actual).mean(1)
        savings[tag] = delta
        length = n*(95+127+159)+63+95
        physical = length*len(m)
        for mask,L in [(accept,191),(~accept,127)]:
            physical += int(np.ceil(mask.sum()/32))*32*L
        positions = dict(accepted=accept.sum(),logical=len(m)*length+accept.sum()*191+(~accept).sum()*127,
                         physical=physical)
        results = dict(coverage=hits[tag].sum(),winner=correct.sum(),positions=positions)
        for key,ix in [('present',yes),('missing',no)]:
            gain = delta[ix]
            results[key] = dict(opened=accept[ix].sum(),right=(accept[ix]&correct[ix]).sum(),
                    cost=actual[ix].mean(),forced=rd['forced'][ix].mean(),
                    right_saved=gain[correct[ix]].sum()/len(ix),wrong_saved=gain[~correct[ix]].sum()/len(ix))
        methods[tag] = results
        effects[tag] = dict(saved=interval(delta[yes]),harm=interval(-delta[no]))
    for a,b in [('Two','Four'),('Two','Rare2'),('Four','Rare4'),('Joint4','Four'),('Joint4','Initial4')]:
        diff = savings[a]-savings[b]
        z = effects[a+'-'+b] = dict(saved=interval(diff[yes]),harm=interval(-diff[no]))
        if b in ('Rare2','Rare4'):
            z['coverage'] = interval((hits[a]-hits[b])[yes])
            point = min(z[k]['estimate'] for k in ('coverage','saved'))>0 and effects[a]['harm']['estimate']<.005
            z['status'] = state([z['coverage'],z['saved']],effects[a]['harm'],point)
    floor = effects['floor'] = interval((savings['Two']-.85*savings['Four'])[yes])
    two = effects['Two']
    ratio = methods['Two']['positions']['logical']/methods['Four']['positions']['logical']
    point = two['saved']['estimate']>=.010 and two['harm']['estimate']<.005 and floor['estimate']>0 and ratio<=.60
    decision = state([two['saved'],floor],two['harm'],point)
    usage = trace['used'].reshape(-1,5)
    unique = usage[:,3]+usage[:,4]
    count = dict(nodes=1022,leaves=192,lexical=trace['info'],visits=usage[:,2].mean(),
                 maximum=usage[:,2].max(),scored=unique.mean(),high=unique.max(),fills=np.count_nonzero(usage[:,4]))
    return dict(decision=decision,effects=effects,methods=methods,budget=count,refs={k:v.mean() for k,v in refs.items()})


def main(out,data,cache):
    p = source(out,data,cache)
    saved = load(out/'verified.json')
    assert saved==load(out/'scores.json') and digest(out/'setup.json')==saved.pop('setup')
    cfg = load(out/'setup.json')
    assert cfg['f383']==panel.F383 and cfg['source']==digest(out/'source.json')
    assert digest(SPEC)==cfg['spec_sha256'] and cfg['frozen']==load(p[383]/'setup.json')['frozen']
    spec = load(SPEC)
    for criterion,row in zip(spec['input']+spec['control']+spec['measurement'],cfg['observations'],strict=True):
        assert criterion['group']==row['group'] and criterion['metric']==row['metric']=='errors'
        assert row['value']==criterion['limit']==0 and row['count']>=criterion['min_count']
    assert cfg['pilot']['suffix']-max(cfg['pilot']['located'],cfg['pilot']['full'])>=.02
    for key,h in cfg['code'].items():
        assert digest(panel.HERE/(key+'.py'))==h
    for key,h in saved.pop('raw').items():
        assert digest(out/(key+'.npz'))==h
    calibrated(p,cfg)
    assert cfg['qualification']==qualify(out,p)
    plan = arrays(out/'bank.npz')
    table = assignment(plan)
    trace = arrays(out/'trace.npz')
    vectors = retrieval(out,p,plan,trace)
    expected = recount(out,plan,cfg['rules'],trace,table,vectors)
    equal_summary(saved,expected)
    timings = load(out/'timings.json')
    for k in ('Two','Four','Rare2','Rare4'):
        v = timings[k]
        assert min(v.values())>0
        near(v['total'],sum(x for z,x in v.items() if z not in ('forced','total')))
    print('Independent CPU decision',expected['decision'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    main(*map(Path,sys.argv[1:]))
