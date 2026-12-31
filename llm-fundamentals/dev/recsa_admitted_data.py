"""F548. No privileged entry in retrieval. Labels enter only to condition learning."""
import numpy as np
import torch

import recsa_interaction_data as old
import recsa_interaction_model as model
from timefold_index import unit
from subword_common import digest,load,vector

SPLITS = {'Train':slice(0,49152),'Val':slice(49152,55296)}
eq = np.testing.assert_array_equal


@torch.no_grad()
def strongest(keys,questions):
    """Direct FP32 search, with the F545 mining convention. No addresses supplied."""
    k = torch.as_tensor(keys,device='cuda',dtype=torch.float32)
    q = torch.as_tensor(unit(questions),device='cuda',dtype=torch.float32)
    ids,values = [],[]
    for part in q.split(256):
        dots = part@k.T
        high,order = dots.topk(17,dim=1,sorted=True)
        ids.append(order)
        values.append(high)
    return torch.cat(ids).cpu().numpy().astype('i4'),torch.cat(values).cpu().numpy()


def found(ids,values):
    own = np.arange(len(ids))
    admitted = (ids[:,:16]==own[:,None]).any(1)
    tie = values[:,15]==values[:,16]
    return np.flatnonzero(admitted&~tie),dict(found=int(admitted.sum()),ties=int(tie.sum()),
        ambiguous=int((admitted&tie).sum()),eligible=int((admitted&~tie).sum()))


def order(n):
    rng = np.random.default_rng(5452)
    times = (3072*256+n-1)//n
    return np.concatenate([rng.permutation(n) for _ in range(times)])[:3072*256].reshape(3072,256).astype('i4')


def profile(keys,q,ids,y,cosine,selection):
    """Count questions where the inserted record is strictly worse than all 15 others."""
    pos = np.arange(len(ids))
    dot = np.empty((len(ids),16))
    for g in np.array_split(pos,len(pos)//256):
        dot[g] = np.sum(keys[ids[g]].astype(float)*unit(q[g])[:,None,:],axis=2)
    result = dict(size=len(selection))
    for name,score in [('dot',dot),('cosine',cosine)]:
        rank = (score>score[pos,y,None]).sum(1)
        result[name] = np.bincount(rank[selection],minlength=16).tolist()
    return result


def slate(files,fit):
    base = np.load(files[540]/'fit.npz')
    keys,queries = base['keys'],base['v']
    records,diag = {},{}
    for split,s in SPLITS.items():
        ids,values = strongest(keys[s],queries[s])
        subset,count = found(ids,values)
        orig = fit[split+'_ids']
        assert len(subset)>=(10000 if split=='Train' else 1000)
        eq(np.sort(ids[subset,:16],axis=1),np.sort(orig[subset],axis=1))
        y = fit[split+'_y']
        eq(orig[np.arange(len(orig)),y],np.arange(len(orig)))
        records.update({split+'_ids':ids,split+'_values':values,split+'_found':subset})
        diag[split] = count
        print(split,count,flush=True)
    n = len(records['Train_found'])
    # Independently sample the same number of distinct F545 training rows.
    rows = np.random.default_rng(5481).choice(49152,n,replace=False)
    records.update(Forced_rows=rows,Found_rows=records['Train_found'],batch=order(n))
    for method in ('Forced','Found'):
        ix = records[method+'_rows']
        diag[method] = profile(keys[:49152],queries[:49152],fit['Train_ids'],fit['Train_y'],
                               fit['Train_x'][:,:,0],ix)
    diag['overlap'] = int(len(np.intersect1d(rows,records['Found_rows'])))
    return records,diag


def exact(old_raw,banks):
    scores = {}
    for i,(vectors,truth,ask) in enumerate(banks):
        k = unit(vectors['key'])
        q = unit(vectors['v'])
        for mode in ('Fold','Rare'):
            p = f'{mode}_{i}_'
            eq(old_raw[p+'truth'],truth)
            eq(old_raw[p+'ask'],ask)
            ids = old_raw[p+'ids']
            score = np.einsum('ijk,ik->ij',k[ids],q)
            np.testing.assert_allclose(score,old_raw[p+'x'][:,:,0],atol=5.e-7,rtol=1.e-6)
            scores[p+'exact'] = score
    return scores


def anchors(files,source,banks,fit,original):
    # Rebuild the pinned inputs and the original scorers before admitting a comparison.
    net = old.encoder(files)
    before = vector(net)
    for k,v in old.training(files,net,source).items():
        eq(v,fit[k])
    views = old.deployment(files,net,source,banks)
    assert torch.equal(before,vector(net))
    meta = load(files[545]/'verified.json')
    nets = {}
    for arm in model.ARMS:
        run = meta['training'][arm]
        path = files[545]/f"{arm}-{run['best']}.pt"
        assert digest(path)==run['hashes'][str(run['best'])]
        m = model.fresh(arm)
        m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        nets[arm] = m.cpu().double().eval()
    model.rank(nets,fit,views)
    for k,v in views.items():
        eq(v,original[k])
    results = model.measures(views)
    assert results==meta['metrics']
    assert results['Rare']['totals']['Combine'][:2]==[2,4]
    assert results['Fold']['totals']['Combine'][:2]==[755,944]
    print('Reconstructed archived features, all F545 finalist sets and original scores',flush=True)
