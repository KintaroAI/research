"""F200. Change the stored history independently of the recent layer-two states."""

import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

from crossed_graph import digest, write
import latent_codec as codec
import latent_message as sender
import search_routes as audit
from story_normalized import normalized
import summary_recursive as root
import summary_source as common
import tree_recall

SPEC = common.SPECS/'00188-summary-history.json'
F195 = '5c77e37e733d92c50a51d6afddd9561e426a85fce9ce525966ce23018636df8d'
F198 = 'fd284ec89988b0702410728f68a2c32477afae398ac956f0a9e081fe8b9fde97'
WIDTH = 2048  # All F158 candidates end by here. Omit only unused right padding.
ARMS = ('Raw','Average','Children',*root.KINDS,'Oracle','Random')


def prepare(rows):
    """Attach a common storage boundary and diagnostic spans to each paired story."""
    rng = np.random.default_rng(200)
    result = []
    for r in rows:
        start,t = r['first'],r['target']
        n = len(r['pair'][0].encode())
        assert n in (3,4) and n == len(r['pair'][1].encode()) and t+n<=WIDTH
        assert 256<=r['gap']<=511 and start+n+r['gap']==t
        cut = (t-128)//root.ROOT*root.ROOT
        assert 128<=t-cut<192 and start>=0 and start+4<=cut
        options = np.arange(cut-3)
        other = int(rng.choice(options[abs(options-start)>=4]))
        assert 0<=other<=cut-4 and set(range(other,other+4)).isdisjoint(range(start,start+4))
        result.append(dict(r,cut=cut,other=other))
    return result


def bind(cache,archive,prior,recipient,phrases,fixture,reference,recursive):
    info,models = common.load(SPEC,__file__,cache,archive,prior,recipient,phrases)
    for path,expected in [(reference,F195),(recursive,F198)]:
        assert digest(path/'verified.json')==expected
        proof = audit.load(path/'verified.json')
        assert proof['setup']==digest(path/'setup.json')
    record = audit.load(reference/'setup.json')
    assert record['selection']==digest(fixture/'verified.json')
    assert record['weights']['Dense-1461']==info['source']
    assert record['code']==audit.sources(*record['code'])
    with normalized(capacity=tree_recall.NATIVE):
        all_rows,all_ids = tree_recall.fixtures(fixture)
    rows = prepare(all_rows[tree_recall.MAIN])
    ids = all_ids[tree_recall.MAIN]
    assert len(rows)==128 and not ids[:,:,:,WIDTH:].any()
    assert record['inputs']==tree_recall.INPUT
    previous = audit.load(reference/'verified.json')['fits']['Dense-1461']
    reference_scores = np.array(previous['scores'])[tree_recall.MAIN]
    assert previous['stats'][2]['both']==95 and reference_scores.shape==(128,2,2)
    assert proof['reference'] and root.qualified(proof['results']['Children'])
    setup = audit.load(recursive/'setup.json')
    assert setup['driver']==digest(Path(root.__file__)) and setup['codec']==info['codec']
    assert setup['source']==info['source'] and setup['spec_sha256']==digest(root.SPEC)
    roots = {}
    for kind in root.KINDS:
        path = recursive/(kind+'.pt')
        assert digest(path)==proof['results'][kind]['weights']
        m,ckpt = sender.load(path)
        assert ckpt['kind']==kind
        roots[kind] = m.requires_grad_(False),(ckpt['mu'],ckpt['scale'])
    info.update(reference=F195,recursive=F198,fixture=record['selection'],input_hash=record['inputs'],
                extra=audit.sources('tree_recall','summary_recursive','story_name','check_story_name'))
    return info,models,roots,rows,ids[:,:,:,:WIDTH].contiguous().cuda(),reference_scores


def positions(rows,key,device):
    return torch.tensor([r[key] for r in rows],dtype=torch.long,device=device)


def payload_cost(arm,rows):
    """Historical arrangement per prefix. Excludes common recent states and model weights."""
    count = np.array([r['cut']//root.ROOT for r in rows])
    slots = {'Raw':root.ROOT,'Children':root.SPAN}.get(arm,1)
    side = 4*root.WIDTH*4+2 if arm in ('Random','Oracle') else 0
    costs = count*slots*root.WIDTH*4+side
    return dict(vectors_per_block=slots,extra=side,mean=float(costs.mean()),
                total=int(costs.sum()),minimum=int(costs.min()),maximum=int(costs.max()))


def earlier(h,rows):
    """h axes are story, original name, candidate, position and feature."""
    t = torch.arange(h.shape[-2],device=h.device)
    before = t[None,:]<positions(rows,'target',h.device)[:,None]
    gap = abs(h[:,:,0]-h[:,:,1]).amax((1,3))
    assert float(gap[before].max())<=1e-5  # No candidate information enters old storage.
    mask = t[None,:]<positions(rows,'cut',h.device)[:,None]
    return h[:,:,0].masked_fill(~mask[:,None,:,None],0.)


def patch(old,raw,rows,key):
    """A declared diagnostic side channel. Positions are shared across variants."""
    out = old.clone()
    for i,r in enumerate(rows):
        slot = slice(r[key],r[key]+4)
        out[i,:,slot] = raw[i,:,slot]
    return out


def histories(models,roots,raw,rows):
    """Only complete blocks before the cutoff enter a compressor."""
    yield 'Raw',raw
    _,first,_,mu,scale = models
    blocks = raw.view(len(rows),2,-1,root.ROOT,root.WIDTH)
    edges = (torch.arange(blocks.shape[2],device=raw.device)+1)*root.ROOT
    keep = edges[None,:]<=positions(rows,'cut',raw.device)[:,None]
    keep = keep[:,None].expand(-1,2,-1)
    selected = blocks[keep]
    assert len(selected)==2*sum(r['cut']//root.ROOT for r in rows)

    def restore(y):
        # Every unused position stays zero until the separate recent stream is joined.
        all_blocks = torch.zeros_like(blocks)
        all_blocks[keep] = y
        return all_blocks.view_as(raw)

    yield 'Average',restore(selected.mean(1,keepdim=True).expand_as(selected))
    grouped = ((selected-mu)/scale).view(-1,root.SPAN,root.WIDTH)
    child = first.encode(grouped).view(-1,root.SPAN,root.WIDTH)

    def decode(message):
        states = first.decoder(message.flatten(0,1)).view_as(selected)
        return restore(states*scale+mu)

    yield 'Children',decode(child)
    for kind in root.KINDS:
        m,stats = roots[kind]
        message = m.encode(root.standardize(child,stats))
        assert message.shape==(len(selected),root.WIDTH)
        result = decode(root.expand(m,message,stats))
        yield kind,result
        if kind=='Ordered':
            yield 'Oracle',patch(result,raw,rows,'first')
            yield 'Random',patch(result,raw,rows,'other')


def join(old,h,rows):
    """[story, history choice, recent choice, candidate, time, D]."""
    pos = torch.arange(h.shape[-2],device=h.device)
    mask = pos[None,:]<positions(rows,'cut',h.device)[:,None]
    return torch.where(mask[:,None,None,None,:,None],old[:,:,None,None],h[:,None])


def reference_join(old,h,rows):
    """Independent concatenation. Order recent states first and history last."""
    return torch.stack([
        torch.cat((old[i,m,:r['cut']],h[i,l,c,r['cut']:]),dim=0)
        for i,r in enumerate(rows) for l in range(2) for c in range(2) for m in range(2)])


def logits(src,old,h,rows,reference=False):
    """Read four pre-byte logit rows, masking the fourth when the name has three bytes."""
    n = len(rows)
    if reference:
        z = codec.upper(src,reference_join(old,h,rows),span=1)
        # Independent candidate indexing in the second join's original row order.
        selected = torch.stack([z[8*i:8*(i+1),r['target']-1:r['target']+3] for i,r in enumerate(rows)])
        return selected.view(n,2,2,2,4,256).permute(0,3,1,2,4,5).contiguous()
    x = join(old,h,rows).flatten(0,3)
    z = codec.upper(src,x,span=1).view(n,8,x.shape[1],256)
    at = positions(rows,'target',h.device)[:,None]+torch.arange(4,device=h.device)-1
    selected = z.gather(2,at[:,None,:,None].expand(-1,8,-1,256))
    return selected.view(n,2,2,2,4,256)


def score(selected,ids,rows):
    """Full log2 probability for each candidate conditioned on both sources."""
    device,n = selected.device,len(rows)
    size = torch.tensor([len(r['pair'][0]) for r in rows],device=device)
    j = torch.arange(4,device=device)
    at = positions(rows,'target',device)[:,None]+j
    # A three-byte name could end on the final byte. Ignore the dummy fourth row.
    where = torch.where(j<size[:,None],at,0)
    token = ids[:,0].long().gather(2,where[:,None].expand(n,2,4))
    byte = token[:,None,None,:,:,None].expand(n,2,2,2,4,1)
    chosen = selected.double().log_softmax(-1).gather(-1,byte).squeeze(-1)
    vals = chosen.masked_fill((j>=size[:,None])[:,None,None,None,:],0)
    return vals.sum(-1).cpu().numpy()/math.log(2.)


def reference_scores(selected,rows):
    """Use the strings from the fixture and a CPU log normalizer."""
    values = selected.double().cpu().numpy()
    out = np.empty((len(rows),2,2,2))
    for i,r in enumerate(rows):
        for c,name in enumerate(r['pair']):
            z = values[i,:,:,c,:len(name),:]
            truth = np.frombuffer(name.encode(),'u1')
            observed = z[:,:,np.arange(len(name)),truth]
            out[i,:,:,c] = (observed-np.logaddexp.reduce(z,axis=-1)).sum(-1)/math.log(2.)
    return out


def metrics(raw):
    """Positive log-odds shift means following the independently supplied source."""
    assert raw.shape[1:]==(2,2,2) and np.isfinite(raw).all()
    d = raw[...,0]-raw[...,1]
    aa,ab,ba,bb = d[:,0,0],d[:,0,1],d[:,1,0],d[:,1,1]
    matched = (aa>0)&(bb<0)
    swapped = (ab>0)&(ba<0)
    mem = ((aa-ba)+(ab-bb))/4
    recent = ((aa-ab)+(ba-bb))/4
    np.testing.assert_allclose(mem+recent,(aa-bb)/2,rtol=0,atol=1e-10)
    return dict(matched=matched, swapped=swapped, strict=matched&swapped,
                recent_strict=matched&(ab<0)&(ba>0), memory=mem, recent=recent)


def crosscheck(raw):
    """Re-score all four cells using each source's own signed log margin."""
    result = metrics(raw)
    for i,row in enumerate(raw):
        a = [row[m,l,m]-row[m,l,1-m] for m in range(2) for l in range(2)]
        b = [row[m,l,l]-row[m,l,1-l] for m in range(2) for l in range(2)]
        assert result['matched'][i]==(min(a[0],a[3])>0)
        assert result['swapped'][i]==(min(a[1],a[2])>0)
        assert result['strict'][i]==(min(a)>0)
        assert result['recent_strict'][i]==(min(b)>0)
        assert abs(result['memory'][i]-sum(a)/4)<1e-10
        assert abs(result['recent'][i]-sum(b)/4)<1e-10
    return result


def summary(values):
    row = {k:int(values[k].sum()) for k in ('matched','swapped','strict','recent_strict')}
    for k in ('memory','recent'):
        v = values[k]
        row[k] = dict(median=float(np.median(v)),positive=int((v>0).sum()),mean=float(v.mean()))
    return row


def controls():
    for key in ('memory','recent','prior'):
        test = np.full((1,2,2,2),-5.)
        for m in range(2):
            for l in range(2):
                test[0,m,l,{'memory':m,'recent':l,'prior':0}[key]] = -1.
        values = crosscheck(test)
        assert values['strict'][0]==(key=='memory') and values['recent_strict'][0]==(key=='recent')
        assert values['matched'][0]==(key!='prior')
        assert values['memory'][0]==(4 if key=='memory' else 0)
        assert values['recent'][0]==(4 if key=='recent' else 0)


def decision(arrays):
    draws = np.random.default_rng(200).integers(0,len(arrays['Raw']),(5000,len(arrays['Raw'])))
    gaps = {}
    for a,b in [('Ordered','Mean'),('Ordered','Set'),('Ordered','Average'),('Oracle','Random')]:
        effect = metrics(arrays[a])['memory']-metrics(arrays[b])['memory']
        ci = np.percentile(effect[draws].mean(1),[2.5,97.5])
        gaps[a+'-'+b] = dict(gain=float(effect.mean()),ci=ci.tolist())
    raw,ordered = (summary(metrics(arrays[k])) for k in ('Raw','Ordered'))
    checks = dict(count=ordered['matched']>=.8*raw['matched'],
                  shift=ordered['memory']['median']>=.8*raw['memory']['median'],
                  positive=ordered['memory']['positive']>=80)
    gain = min(gaps['Ordered-'+k]['ci'][0] for k in ('Mean','Set'))>0
    status = 'negative' if not all(checks.values()) else ('success' if gain else 'inconclusive')
    return dict(decision=status,checks=dict(checks,gain=gain),contrasts=gaps)


def lower(src,x):
    return codec.lower(src,x.flatten(0,2)).view(*x.shape,root.WIDTH)


def causal(src,rows,x):
    """Test every scored offset under edits starting at that byte."""
    h = lower(src,x)
    z = logits(src,earlier(h,rows),h,rows)
    errors = []
    for offset in range(4):
        at = [min(offset,len(r['pair'][0])-1) for r in rows]
        where = torch.tensor([r['target']+delta for r,delta in zip(rows,at)],device=x.device)
        mask = torch.arange(x.shape[-1],device=x.device)[None,:]>=where[:,None]
        changed = torch.where(mask[:,None,None,:],255-x,x)
        altered = lower(src,changed)
        alt = logits(src,earlier(altered,rows),altered,rows)
        errors.append(max(float(abs(g[...,j,:]-v[...,j,:]).max()) for g,v,j in zip(z,alt,at)))
    return max(errors)


@torch.no_grad()
def preflight(src,rows,ids,reference):
    controls()
    scores,constant,errors = [],[],[]
    for i in range(0,len(rows),2):
        batch,x = rows[i:i+2],ids[i:i+2]
        h = lower(src,x)
        old = earlier(h,batch)
        for dest,history in [(scores,old),(constant,old[:,:1].expand_as(old))]:
            selected = logits(src,history,h,batch)
            prob = score(selected,x,batch)
            errors.append(float(abs(prob-reference_scores(selected,batch)).max()))
            dest.append(prob)
    raw = np.concatenate(scores)
    repeated = np.concatenate(constant)
    stat = summary(crosscheck(raw))
    same = max(float(abs(crosscheck(repeated)['memory']).max()),float(abs(repeated[:,0]-repeated[:,1]).max()))
    matched = np.stack([raw[:,0,0],raw[:,1,1]],axis=1)
    delta = float(abs(matched-reference).max())
    choices = lambda z: (z[:,0,0]>z[:,0,1]) & (z[:,1,1]>z[:,1,0])
    assert choices(reference).sum()==95
    mismatches = int((choices(matched)!=choices(reference)).sum())
    leak = causal(src,rows[:2],ids[:2])
    obs = {('errors','identity'):(0,4), ('errors','rows'):(0,len(rows)),
           ('errors','selection'):(0,len(rows)), ('errors','known'):(0,3),
           ('errors','matched'):(mismatches,len(rows)), ('min','positive'):(stat['memory']['positive'],len(rows)),
           ('median','influence'):(stat['memory']['median'],len(rows)), ('max','constant'):(same,len(rows)),
           ('max','reference'):(delta,reference.size), ('max','scores'):(max(errors),raw.size),
           ('max','causal'):(leak,4)}
    print('admission',stat,obs,flush=True)
    return dict(raw=stat,scores=raw.tolist(),observations=common.observations(SPEC,obs))


@torch.no_grad()
def main(mode,out,cache,archive,prior,recipient,phrases,fixture,reference,recursive):
    start = time.monotonic()
    info,models,roots,rows,ids,baseline = bind(cache,archive,prior,recipient,phrases,fixture,reference,recursive)
    out.mkdir(exist_ok=True,parents=True)
    gate = out/'setup.json'
    if mode=='preflight':
        write(gate,dict(info,**preflight(models[0],rows,ids,baseline)))
        return
    verify = mode=='verify'
    setup = audit.load(gate)
    assert mode in ('run','verify') and all(setup[k]==v for k,v in info.items())
    assert setup['raw']['matched']==95 and setup['raw']['memory']['median']>=.5
    pieces = {k:[] for k in ARMS}
    for i in range(0,len(rows),2):
        batch,x = rows[i:i+2],ids[i:i+2]
        h = lower(models[0],x)
        for kind,old in histories(models,roots,earlier(h,batch),batch):
            selected = logits(models[0],old,h,batch,reference=verify)
            actual = score(selected,x,batch)
            check = reference_scores(selected,batch)
            assert abs(actual-check).max()<=1e-6
            pieces[kind].append(selected.cpu().numpy())
    answers,stats = {},{}
    for kind,slices in pieces.items():
        selected = np.concatenate(slices)
        answers[kind] = score(torch.as_tensor(selected,device=ids.device),ids,rows)
        assert abs(answers[kind]-reference_scores(torch.from_numpy(selected),rows)).max()<=1e-6
        path = out/(kind+'.npz')
        digest_rows = common.persist(path,dict(logits=selected,scores=answers[kind]),verify)
        stats[kind] = dict(summary(crosscheck(answers[kind])),rows=digest_rows,cost=payload_cost(kind,rows))
        print(kind,stats[kind],flush=True)
    np.testing.assert_allclose(answers['Raw'],setup['scores'],atol=1e-6,rtol=0)
    obj = dict(setup=digest(gate),rows=rows,results=stats,**decision(answers))
    common.done(out,obj,verify)
    print('seconds',round(time.monotonic()-start,2),flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
