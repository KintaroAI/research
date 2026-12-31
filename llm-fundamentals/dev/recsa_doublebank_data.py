"""F561. Join existing histories without rewriting addresses, questions or outcomes."""
import numpy as np

import audit311
import recsa_blendlist_data as prior
import recsa_streamrank_data as stream
from freshnames_panel import documents
from recsa_utility_data import archive
from subword_common import HERE,digest,load

SPEC = HERE.parent/'tasks/00549-recsa-doublebank.json'
PINS = {551:('finalists','8dd9185e9e7af14c28a7302ae9c41742acd637fc52a6c6321a91f83b39fdefef'),
        555:('blendlist','c4281a61bbbf23b9d30c86f15346276c46dbef5218ce388bb7633120604ba582')}
CODE = ('recsa_doublebank','recsa_doublebank_data','recsa_doublebank_search','recsa_doublebank_read',
        'recsa_doublebank_stats','test_recsa_doublebank','audit561','audit561_search',
        'audit561_stats','audit311')
PANELS = (478,542)
N,Q = 49152,3072
eq = np.testing.assert_array_equal


def bind(root):
    cfg,paths,*others = prior.bind(root)
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for num,(label,pin) in PINS.items():
        path = paths[num] = root/f'exp_{num:05d}'/('001_'+label)
        assert digest(path/'verified.json')==digest(path/'scores.json')==pin
        ref = load(path/'verified.json')
        assert ref['setup']==digest(path/'setup.json')
        for k,h in load(path/'setup.json')['code'].items():
            assert digest(HERE/(k+'.py'))==h
            cfg['code'][k] = h
        cfg['archives'][str(num)] = pin
    assert digest(paths[551]/'outcomes.npz')==load(paths[551]/'verified.json')['raw']
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in CODE})
    cfg['spec_sha256'] = digest(SPEC)
    return cfg,paths,*others


def panel(path):
    cfg = load(path/'setup.json')
    assert cfg['sources']==digest(path/'sources.npz') and cfg['origins']==digest(path/'rows.json')
    meta = load(path/'rows.json')
    names = list(documents(meta))
    assert len(set(names))==len(names)==50944
    rows = meta['active']
    order = np.lexsort(([x['index'] for x in rows],[x['shard'] for x in rows]))
    assert sorted(np.unique([x['shard'] for x in rows],return_counts=True)[1])==[1536,1536]
    src = dict(np.load(path/'sources.npz'))
    return src,order,set(names)


def join(paths):
    packets = [panel(paths[n]) for n in PANELS]
    assert packets[0][2].isdisjoint(packets[1][2])
    rows,target,banks = [],[],[]
    for j,(src,ix,_) in enumerate(packets):
        rows.append(src['active'][ix])
        x = np.vstack((src['active'][:,:128],src['fill']))
        assert src['bank'].shape==(2,N) and len(x)==N+Q//2
        assert all(len(np.unique(bank))==N for bank in src['bank'])
        banks.append(x[src['bank']])
        ids = np.full((2,len(x)),-1,dtype='i4')
        for b,bank in enumerate(src['bank']):
            ids[b,bank] = np.arange(N)+j*N
        target.append(ids[:,ix])
    y = np.vstack(rows)
    bank = np.concatenate(banks,axis=1)
    truth = np.hstack(target)
    eq((truth>=0).sum(0),np.ones(len(y)))
    present = (truth[1]>=0).astype('i4')
    eq(bank[present,truth[present,np.arange(len(y))]],y[:,:128])
    return dict(query=y[:,224:320],target=y[:,320:],source=y[:,:128],truth=truth,
                bank=bank,orders=np.stack([p[1] for p in packets]))


def check_overlap(root,paths,combined):
    # Test exact windows even when a copy starts partway through another record.
    # Separators above the vocabulary rule out false cross-record matches.
    source,q,y = (combined[k] for k in ('source','query','target'))
    rows = combined['bank'].reshape(-1,128)
    wanted = set(map(bytes,source))
    hits = [v for v in map(bytes,rows) if v in wanted]
    assert len(hits)==len(set(hits))==len(wanted)==6144
    stream_ids = np.pad(rows,((0,0),(0,1)),constant_values=65535).ravel()
    for part in (q,y):
        assert len(set(map(bytes,part)))==len(q)
        assert not audit311.overlap(stream_ids,np.ascontiguousarray(part)).any()
    history = {}
    for n in PANELS:
        src,_,_ = panel(paths[n])
        stream.exclusion(root,paths,src)
        history[str(n)] = load(paths[n]/'setup.json')['screen']
    return dict(documents=2*50944,queries=len(y),tests=len(rows),
                prior_F342={k:v.get('F342_distractors_only') for k,v in history.items()})


def keys(paths,b):
    older = archive(paths[478],f'b{b}-keys','key')['key']
    later = archive(paths[542],f'b{b}-routes','key')['key']
    return np.vstack((older,later))


def indexes(paths,b):
    earlier = archive(paths[478],f'b{b}-tree','order','summary')
    later = archive(paths[555],'search',f'{b}_order',f'{b}_nodes')
    first = earlier['order']
    second = later[f'{b}_order']
    return np.vstack((first,second+N)),earlier['summary'],later[f'{b}_nodes']


def reference(paths,samples):
    # F478 permuted the prompts independently in each bank. Undo it before comparison.
    prior_old = np.load(paths[551]/'outcomes.npz')
    old_order = np.load(paths[478]/'sources.npz')['ask']
    old_slots = np.stack([np.argsort(a)[samples['orders'][0]]+b*Q for b,a in enumerate(old_order)])
    old = prior_old['recent'][old_slots]
    new = archive(paths[549],'Even-Recent','cost')['cost'].reshape(2,Q,32)
    original = archive(paths[555],'Mix','cost')['cost'].reshape(2,Q,32)
    eq(old[0],old[1])
    eq(new[0],new[1])
    return dict(earlier=prior_old['Rare_Found_Shared'][old_slots],slots=old_slots,
                held=original,recent=np.vstack((old[0],new[0])))
