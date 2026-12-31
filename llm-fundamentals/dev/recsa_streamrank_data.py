"""F553. Apply F548 only to real F542 shortlists with all selection inputs visible."""
import numpy as np
import torch

import lexbank_index as index
import lexvote_index as vote
import recsa_repeatread_data as previous
import recsa_stream_read as reader
from recsa_interaction_data import features
from recsa_interaction_model import fresh,score
from recsa_utility_data import archive
from subword_common import HERE,digest,load,fingerprint,vector

SPEC = HERE.parent/'tasks/00541-recsa-streamrank.json'
MODULES = ('recsa_streamrank','recsa_streamrank_data','recsa_streamrank_stats',
           'test_recsa_streamrank','audit553','audit553_stats','audit545')
SELECT = ('Even','RareKeys')
MODES = ('Original','Exact','Found')
READ = ('Shared','Pointer')
eq = np.testing.assert_array_equal


def frozen(models,count,net):
    return previous.frozen(models,count)+[fingerprint(vector(net).numpy())]


def bind(root):
    cfg,paths,models,count,panels,_,pilot = previous.setup(root)
    torch.cuda.set_per_process_memory_fraction(.35)
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    cfg.update(spec_sha256=digest(SPEC))
    for n,suffix in [(540,'canopy'),(545,'interaction'),(548,'admitted'),(549,'repeatread')]:
        p = paths[n] = root/f'exp_{n:05d}/001_{suffix}'
        report = load(p/'verified.json')
        assert report==load(p/'scores.json') and report['setup']==digest(p/'setup.json')
        setup = load(p/'setup.json')
        assert cfg['device']==setup['device'] or n==540
        for k,v in setup['code'].items():
            assert digest(HERE/(k+'.py'))==v
            cfg['code'][k] = v
        cfg['archives'][str(n)] = digest(p/'verified.json')
        if n!=549:
            assert digest(p/'outputs.npz')==report['raw'] and digest(p/'fit.npz')==report['fit']
    assert cfg['frozen']==setup['frozen']
    cfg['code'].update({m:digest(HERE/(m+'.py')) for m in MODULES})
    info = load(paths[548]/'verified.json')['training']['FoundCombine']
    step = info['best']
    path = paths[548]/f'FoundCombine-{step}.pt'
    assert step==3072 and digest(path)==info['hashes'][str(step)]
    net = fresh('Combine')
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    net.cpu().double().eval().requires_grad_(False)
    with np.load(paths[548]/'fit.npz') as f:
        ranker = (net,f['Found_mean'],f['Found_sd'])
    cfg.update(frozen=frozen(models,count,net),checkpoint=digest(path))
    packet,order = previous.restore(paths[542],load(paths[542]/'setup.json'))
    assert len(order)==3072 and np.array_equal(packet['active'][order,224:320],panels['Even']['query'][:3072])
    return cfg,paths,models,count,panels,pilot,packet,order,ranker


def exclusion(root,paths,packet):
    offset = np.load(paths[540]/'fit.npz')['offsets']
    f = root/'exp_00257/001_corpus'
    assert digest(f/'train.bin')==load(f/'verified.json')['splits']['train']['sha']
    train = np.memmap(f/'train.bin',dtype='<u2',mode='r')
    examples = train[offset[:,None]+np.arange(320)]
    queries = np.vstack((packet['active'],packet['pilot']))
    entire = np.vstack((queries[:,:128],packet['fill']))
    for cohort,record in ((examples[:,:128],entire),(examples[:,224:],queries[:,224:320])):
        old = set(map(bytes,cohort))
        assert len(old)==55296 and old.isdisjoint(map(bytes,record))


def compare(ranker,x):
    m,mean,sd = ranker
    return score(m,'Combine',torch.as_tensor((x-mean)/sd)).cpu().numpy()


def replay(paths,ranker):
    with np.load(paths[545]/'outputs.npz') as old,np.load(paths[548]/'outputs.npz') as known:
        for bank in (0,1):
            for family in ('Fold','Rare'):
                first = f'{family}_{bank}_'
                x = old[first+'x']
                z = compare(ranker,x)
                eq(z,known[first+'FoundCombine_scores'])
                eq(np.take_along_axis(old[first+'ids'],np.argsort(-z,axis=1,kind='stable'),1),
                   known[first+'FoundCombine'])
                np.testing.assert_allclose(compare(ranker,x[:,::-1].copy()),z[:,::-1],atol=1.e-11,rtol=0)


def pairs(routes,name,q):
    k,v = routes['key'],routes['v']
    if name=='Even':
        ids = vote.shortlist(k,v,routes['visited'])
        original = ids[:,:2]
    else:
        ids = routes['pool']
        original = index.decide('RareKeys',q,None,None,ids,k,v)
    assert ids.shape==(3072,16) and ids.min()>=0 and ids.max()<49152
    assert (np.diff(np.sort(ids),axis=1)>0).all()
    eq(original,routes[name])
    return ids,original


def exact(k,v,ids):
    return np.einsum('ijk,ik->ij',index.unit(k)[ids],index.unit(v))


def proposals(paths,writer,ranker,packet,order):
    """Returns both unlabelled lists. No eligibility or future text is consulted."""
    raw = {}
    q = packet['active'][order,224:320]
    v = reader.encode(writer,q)
    material = np.vstack([packet['active'][:,:128],packet['fill']])
    for b,bank in enumerate(packet['bank']):
        records = material[bank]
        routes = archive(paths[542],f'b{b}-routes')
        eq(v,routes['v'])
        left,right = reader.encode(writer,records[:,:64]),reader.encode(writer,records[:,64:])
        k = reader.combine(right,left)
        eq(k,routes['key'])
        used = []
        for name in SELECT:
            ids,base = pairs(routes,name,q)
            used.append(ids)
            x = features(records,q,(k,left,right),v,writer.prior,writer.letters,ids)
            sim = exact(k,v,ids)
            np.testing.assert_allclose(x[:,:,0],sim,atol=1.e-6,rtol=0)
            scores = compare(ranker,x)
            def pick(values):
                return np.take_along_axis(ids,np.argsort(-values,axis=1,kind='stable')[:,:2],axis=1)
            for field,val in dict(features=x,score=scores,cos=sim,ids=ids,Original=base,
                                  Exact=pick(sim),Found=pick(scores)).items():
                raw[f'{name}_{b}_{field}'] = val
        # Keep only halves touched by either shortlist, for independent CPU checks.
        slots = np.unique(np.vstack(used))
        raw[f'{b}_halves'] = np.stack((left[slots],right[slots]),axis=1)
    return raw


def select(paths,raw,name,mode,packet,order,panel):
    """Only the evaluator uses availability and labels, after the pairs are fixed."""
    material = np.vstack([packet['active'][:,:128],packet['fill']])
    rows = []
    for b,bank in enumerate(packet['bank']):
        p = f'{name}_{b}_'
        chosen = raw[p+mode]
        ids = raw[p+'ids']
        slots = (chosen[:,:,None]==ids[:,None]).argmax(2)
        eq(np.take_along_axis(ids,slots,axis=1),chosen)
        route = archive(paths[542],f'b{b}-routes','key','v')
        sim = reader.cosine(route['key'][chosen],route['v'])
        hits = bank[chosen]==order[:,None]
        covered = (bank[ids]==order[:,None]).any(1)
        rows.append(dict(records=material[bank[chosen]],cosine=sim,hit=hits,covered=covered))
    z = {k:np.concatenate([row[k] for row in rows]) for k in rows[0]}
    if mode=='Original':
        for k in ('records','cosine'):
            eq(z[k],panel[k])
        eq(np.where(z['hit'].any(1),z['hit'].argmax(1)+1,0),panel['source'])
    assert not z['covered'][~panel['present']].any()
    z.update(query=panel['query'],target=panel['target'])
    return z
