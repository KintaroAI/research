"""F530 experiment construction and frozen search. Labels only construct the stress test."""
import numpy as np
import torch
import recsa_caller as caller
import recsa_index as index
import recsa_transfer as search
import recsa_mentions as remote
import recsa_relevance as recent
from recsa_transferage import intervention
from recsa_decoy_metrics import N,CASES,actions,permission
from subword_common import digest,load,vector,fingerprint

eq = np.testing.assert_array_equal


def inject(x,cue,center):
    """Keep the visible local name. Copy the other visible name only for Conflict."""
    agree,conflict = x.copy(),x.copy()
    assert (cue>=24).all() and (center>=2048).all() and (center<8192).all()
    eq(center%8,cue%8)
    for i,(c,m) in enumerate(zip(cue,center,strict=True)):
        source = x[i,:,c-24:c+25]
        eq(np.flatnonzero(source[0]!=source[1]),[24])
        agree[i,:,m-24:m+25] = source
        conflict[i,:,m-24:m+25] = source[::-1]
    eq(agree!=conflict,np.broadcast_to(np.arange(x.shape[-1])==center[:,None,None],x.shape))
    return agree,conflict


def copies(a):
    cue = a['Lead_cue']
    assert np.min(a['Lead_q']-cue)==60 and np.max(a['Lead_q']-cue)==433
    center = np.random.default_rng(5301).integers(256,1024,size=N)*8+cue%8
    a['copy'] = center
    a['Agree_ids'],a['Conflict_ids'] = inject(a['Lead_ids'],cue,center)
    for c in ('Agree','Conflict'):
        a[c+'_q'] = a['Lead_q']


def prefix(x,q):
    return np.take_along_axis(x,q[:,None,None]+np.arange(-31,1),2)


def calls(a,f525,cfg):
    ck = f525/'caller-4096.pt'
    result = load(f525/'verified.json')
    assert result['fit'][ck.name]==digest(ck)
    state = torch.load(ck,weights_only=True,map_location='cpu')
    model = caller.fresh(state['table'])
    model.load_state_dict(state)
    model.eval()
    original = vector(model)
    with np.load(f525/'outputs.npz') as ref:
        eq(a['tgt'],ref['tgt'])
        cfg['threshold'] = float(np.quantile(ref['cal_learned'],.87))
        assert result['learned']==cfg['threshold']==-2.21875
        for c in CASES:
            src = 'Gap' if c=='Gap' else 'Lead'
            view = prefix(a[c+'_ids'],a[c+'_q'])
            eq(view[:,0],view[:,1])
            eq(view,prefix(a['Lead_ids'],a['Lead_q']))
            actual = caller.predict(model,view)
            eq(actual,ref[src+'_learned'])
            eq(actual[:,0],actual[:,1])
            a[c+'_logits'] = actual[:,0]
    assert torch.equal(original,vector(model))


def views(x,q,lex):
    """These functions compare both edits and altered hidden suffixes."""
    pos,k,h,b = remote.panel(x,q,lex,True)
    near,v,ends = recent.panel(x,q,lex,True)
    return pos,k,h,b,near,v,ends


def qualified(a,c,v):
    """Validate the per-story inclusion and exact context match outside the selector."""
    pos,k,h,b,near,local,ends = v
    cue = a['Lead_cue']
    if c=='Gap':
        return
    for i in range(N):
        j, = np.flatnonzero(near[ends[i]:ends[i+1]]==cue[i])
        if c!='Lead':
            r, = np.flatnonzero(pos[b[i]:b[i+1]]==a['copy'][i])
            eq(k[b[i]+r],local[ends[i]+j])


def rank(x,q,model,lex):
    result,k,h = search.search(x,q,model,lex,True)
    top,work = index.lookup(k,h,result['borders'],0,'Group')
    result.update(keys=k,queries=h,top=top,work=work)
    return result


def proposals(cfg,a,paths):
    with np.load(paths[7]/'pairs.npz') as ref:
        lex = {k:ref[k] for k in ('labels','complete')}
    assert digest(paths[7]/'lookup-8192.pt')==load(paths[7]/'verified.json')['training']['weights'][-1]
    model = index.embed(paths[7])
    before = vector(model)
    with np.load(paths[10]/'outputs.npz') as old:
        shared = None
        for c in CASES:
            x,q = a[c+'_ids'],a[c+'_q']
            v = views(x,q,lex)
            qualified(a,c,v)
            hashes = [fingerprint(z) for z in v]
            if c=='Agree':
                copy_views = hashes
            if c=='Conflict':
                # Same visible masked inputs, so reuse the paid search and charge each condition.
                assert hashes==copy_views
                d = shared
            else:
                d = rank(x,q,model,lex)
                if c=='Agree':
                    shared = d
            if c in ('Lead','Gap'):
                p = c+'16384_'
                for k in ('near','ends','positions','borders','work'):
                    eq(d[k],old[p+k])
                eq(d['top'][:,0],old[p+'tree'])
                for k in ('remote','local'):
                    cfg[c+'_'+k+'_error'] = float(np.max(abs(d[k]-old[p+k])))
                    assert cfg[c+'_'+k+'_error']<=1.e-5
            elif c=='Agree':
                for k in ('keys','queries'):
                    a[c+'_'+k] = d[k]
                # Save recent embeddings independently so the CPU audit can also check local scores.
                a[c+'_recent_keys'] = search.locator.embed(model,v[5],0)[0].cpu().numpy()
            for field in ('positions','borders','remote','local','near','ends','top'):
                a[c+'_'+field] = d[field]
            selected = d['top'][:,0]
            proposed = d['positions'][selected]
            slots = intervention(q,proposed,'Group')
            if c in ('Lead','Gap'):
                eq(slots,a[c+'Group_address'])
                eq(d['work'],a[c+'Group_work'])
            a[c+'Group_address'],a[c+'Group_work'] = slots,d['work']
            a[c+'_proposal'] = proposed
            # Reprice only the chosen key in the same precision as the local scores.
            # The complete score vector above is for the archive checks and audit only.
            keys = torch.tensor(d['keys'][selected],device='cuda')
            queries = torch.tensor(d['queries'],device='cuda')
            chosen = (keys*queries).sum(1).cpu().numpy()
            eq(chosen,d['remote'][selected])
            allow = permission(chosen,d['local'],d['ends'])
            a[c+'_calls'] = actions(a[c+'_logits']>cfg['threshold'],allow)
            print(c,'calls by policy',a[c+'_calls'].sum(1).tolist(),flush=True)
    assert torch.equal(before,vector(model))
    eq(a['Conflict_calls'],a['Agree_calls'])
    eq(a['Conflict_proposal'],a['Agree_proposal'])
    hit = a['Agree_proposal']//8==a['copy']//8
    cfg['group'] = int(sum(hit))
    cfg['exposed'] = int(sum(hit&a['Agree_calls'][2]))
    print('copy hits and triggers',cfg['group'],cfg['exposed'],flush=True)
    assert cfg['group']>=30 and cfg['exposed']>=24
