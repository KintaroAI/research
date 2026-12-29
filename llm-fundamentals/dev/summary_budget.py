"""F222. Reuse F218 Child attention to choose several disjoint raw reads."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from crossed_graph import digest, write
import summary_detail as detail
import summary_history as old
import summary_query as q
import summary_source as common

SPEC = common.SPECS/'00210-summary-budget.json'
F218 = '16e39c29eb9e03bee2ea731358593d3d8735e83d817c3880633e944961edb5f1'
BUDGETS = (4,8,16,32,64)
POLICIES = ('ChildRise','ChildTransferRise','Early')
# The two numbers are width per span, then number of starts per crossing.
SHAPE = {k+str(b):((b,1) if k=='Early' else (4,b//4))
         for b in BUDGETS for k in POLICIES}
SHAPE['Window16'] = (16,1)
ARMS = tuple(SHAPE)
REFERENCES = ('Raw','Ordered','Oracle4')
KNOWN = dict(Raw=94, Ordered=0, Oracle4=92, Early4=10, Early64=87,
             ChildRise4=26, ChildTransferRise4=9)


def admitted(setup,spec):
    g = q.audit.load(spec)
    rules = g['input']+g['control']+g['measurement']
    for obs,rule in zip(setup['observations'],rules,strict=True):
        assert (obs['metric'],obs['group'])==(rule['metric'],rule['group'])
        v,limit = obs['value'],rule['limit']
        assert obs['count']>=rule['min_count'] and np.isfinite(v)
        assert {'==':v==limit,'<=':v<=limit}[rule['op']]


def bind(index,query,*paths):
    """Verify every upstream archive. Only the Child table and cuts drive selection."""
    assert digest(SPEC.with_suffix('.md'))==q.audit.load(SPEC)['plan_sha256']
    info,models,roots,rows,ids,prior = detail.bind(query,*paths)
    assert digest(index/'scores.json')==digest(index/'verified.json')==F218
    saved = q.audit.load(index/'verified.json')
    assert saved['setup']==digest(index/'setup.json')
    setup = q.audit.load(index/'setup.json')
    assert all(setup[k]==v for k,v in info.items()) and setup['strict']==detail.KNOWN
    admitted(setup,detail.SPEC)
    assert saved['rows']==json.loads(json.dumps(rows)) and len(rows)==128
    assert set(saved['results'])==set(detail.ARMS) and len(detail.ARMS)==15
    assert saved['signals']==digest(index/'signals.npz')
    with np.load(index/'signals.npz') as tables:
        signal,donor = tables['Child'],tables['donor']
    # Reconstruct and check the F218 assignment from lengths alone.
    cuts = [r['cut'] for r in rows]
    members,groups = detail.transfer(cuts)
    assert donor.dtype==np.dtype('<u2') and saved['groups']==groups
    np.testing.assert_array_equal(members,donor)
    assert {len(r['pair'][0]) for r in rows}=={3,4}
    assert all(c>=128 and c%64==0 for c in cuts)
    ref,loc = {},{}
    for k in REFERENCES+('Early4',):
        ref[k],loc[k] = prior[0][k],prior[1][k]
    early = query/'Early64.npz'
    assert digest(early)==q.audit.load(query/'verified.json')['results']['Early64']['rows']
    with np.load(early) as data:
        ref['Early64'],loc['Early64'] = data['scores'],data['addresses']
    for name,item in saved['results'].items():
        path = index/(name+'.npz')
        assert digest(path)==item['rows']
        if name in KNOWN:
            with np.load(path) as data:
                ref[name],loc[name] = data['scores'],data['addresses']
    assert set(ref)==set(KNOWN)
    for k in KNOWN:
        assert ref[k].shape==(128,2,2,2) and np.isfinite(ref[k]).all()
        assert int(old.crosscheck(ref[k])['strict'].sum())==KNOWN[k]
    info.update(detail=F218,detail_driver=info['driver'],detail_spec=info['spec_sha256'],
                detail_auditor=info['auditor'],auditor=digest(Path(__file__).with_name('audit222.py')),
                driver=digest(Path(__file__)),spec_sha256=digest(SPEC))
    return info,models,roots,rows,ids,dict(base=ref,anchors=loc,signal=signal,
                 donor=donor,groups=groups,signals=saved['signals'])


def select(table):
    """[old,recent,past/last,head,offset] in, only ordered start lists out."""
    assert table.shape[:4]==(2,2,2,8) and table.ndim==5
    c = table.shape[-1]
    assert 128<=c<=65535 and c%64==0 and table.dtype==np.float64
    assert np.isfinite(table).all() and table.min()>=0 and table.sum(-1).max()<=1+1e-7
    score = np.maximum(0.,table[:,:,1]-table[:,:,0]).sum(2)
    def windows(width):
        return np.lib.stride_tricks.sliding_window_view(score,width,axis=-1).sum(-1)
    four = windows(4)
    many = np.empty((2,2,16),'<u2')
    for j in range(16):
        many[:,:,j] = four.argmax(-1)
        if j<15:
            for m,l in np.ndindex(2,2):
                a = int(many[m,l,j])
                four[m,l,max(0,a-3):a+4] = -np.inf
    one = windows(16).argmax(-1).astype('<u2')
    return many,one[...,None]


def expanded(name,starts,cuts):
    """Sorted union for validation and coverage. Keep the original rank order on disk."""
    width,k = SHAPE[name]
    assert starts.shape==(len(cuts),2,2,k) and starts.dtype==np.dtype('<u2')
    pos = starts.astype(int)[...,None]+np.arange(width)
    pos = np.sort(pos.reshape(len(cuts),2,2,k*width),axis=-1)
    assert (np.diff(pos,axis=-1)>0).all()
    assert (pos[...,-1]<np.asarray(cuts)[:,None,None]).all()
    return pos


def choose(signal,cuts,donor):
    """All arms are fixed without seeing story metadata, raw states or answers."""
    n = len(cuts)
    assert signal.shape==(2,2,2,8,sum(cuts))
    np.testing.assert_array_equal(np.sort(donor),np.arange(n))
    assert (donor!=np.arange(n)).all() and np.array_equal(np.asarray(cuts)[donor],cuts)
    many,one = zip(*(select(v) for v in np.split(signal,np.cumsum(cuts)[:-1],axis=-1)),strict=True)
    ranked = np.stack(many)
    starts = {'Window16':np.stack(one)}
    for b in BUDGETS:
        k = b//4
        starts[f'ChildRise{b}'] = ranked[...,:k].copy()
        starts[f'ChildTransferRise{b}'] = ranked[donor,...,:k]
        starts[f'Early{b}'] = np.zeros((n,2,2,1),'<u2')
    opened = {name:expanded(name,starts[name],cuts) for name in ARMS}
    for prev,b in zip(BUDGETS,BUDGETS[1:]):
        for method in POLICIES:
            left,right = (opened[method+str(size)] for size in (prev,b))
            # Compare sorted sets per crossing, never across prompts.
            assert (left[...,None]==right[...,None,:]).any(-1).all()
    return starts,opened


def memory(coarse,archive,starts,width,h,verify=False):
    """Use each crossing's own old source. Only selected raw slices enter the answer."""
    n = len(coarse)
    assert len(starts)==len(archive)==len(h)==n and starts.shape[1:3]==(2,2)
    output = h.new_zeros(h.shape)
    for i,root in enumerate(coarse):
        c = root.shape[1]
        assert root.shape==archive[i].shape and root.shape[0]==2
        if not verify:
            output[i,:,:,:c] = root[:,None]
        for m,l in np.ndindex(2,2):
            cursor = 0
            parts = []
            for start in sorted(map(int,starts[i,m,l])):
                end = start+width
                assert cursor<=start<end<=c
                piece = archive[i][m,start:end]
                if verify:
                    parts.extend((root[m,cursor:start],piece))
                else:
                    output[i,m,l,start:end] = piece
                cursor = end
            if verify:
                output[i,m,l,:c] = torch.cat([*parts,root[m,cursor:]],0)
    return output


def check_starts(choices,anchors):
    for k in ('ChildRise4','ChildTransferRise4','Early4','Early64'):
        np.testing.assert_array_equal(choices[k][...,0],anchors[k])


def fixtures():
    """Damaged readout, tie, overlapping peaks and in-place reloading controls."""
    old.controls()
    p = np.zeros((2,2,2,8,128))
    assert (select(p)[0]==np.arange(0,64,4)).all() and not select(p)[1].any()
    p[:,:,1,0,7:12] = .125
    p[:,:,1,0,55:59] = .08
    selected,_ = select(p)
    assert (selected[...,:2]==[7,55]).all()
    h = torch.zeros((1,2,2,128,1))
    raw = torch.arange(256).reshape(1,2,128,1).float()+1
    actual = memory([h[0,:,0]],raw,selected[None,...,:2],4,h)
    expected = h.clone()
    for a in (7,55):
        expected[:,:,:,a:a+4] = raw[:,:,None,a:a+4]
    assert torch.equal(actual,expected)


def admission_checks(models,roots,rows,ids,saved):
    fixtures()
    cuts = [r['cut'] for r in rows]
    donor,groups = detail.transfer(cuts)
    np.testing.assert_array_equal(donor,saved['donor'])
    assert groups==saved['groups']
    starts,opened = choose(saved['signal'],cuts,donor)
    check_starts(starts,saved['anchors'])
    predictions = {k:[] for k in KNOWN}
    signals,errors,attn = [],[],[]
    for i in range(0,len(rows),2):
        sl = slice(i,i+2)
        batch,x = rows[sl],ids[sl]
        spec = detail.layout(batch)
        views,recent,raw = detail.prompt(models,roots,x,spec)
        estimate,local,archive = q.prompt(models,roots,x,spec)
        h = old.lower(models[0],x)
        torch.testing.assert_close(raw,archive,atol=0,rtol=0)
        errors.append(float((raw-old.earlier(h,batch)).abs().max()))
        for j,r in enumerate(batch):
            torch.testing.assert_close(views['Root'][j],estimate[j],atol=0,rtol=0)
            torch.testing.assert_close(recent[j],local[j],atol=0,rtol=0)
            errors.append(float((h[j,:,:,r['cut']:r['target']]-recent[j][:,None]).abs().max()))
            p,gap = q.probabilities(models[0],views['Child'][j],recent[j],check=i==0)
            signals.append(p)
            if i==0:
                attn.append(gap)
        for name in KNOWN:
            if name in REFERENCES:
                states = q.get_history(name,estimate,archive,saved['anchors'][name][sl])
            else:
                states = memory(estimate,views['Raw'],starts[name][sl],SHAPE[name][0],h)
            z = q.logits(models[0],states,h,batch)
            assert z.isfinite().all()
            predictions[name].append(old.score(z,x,batch))
    np.testing.assert_array_equal(np.concatenate(signals,-1),saved['signal'])
    scores = {k:np.concatenate(v) for k,v in predictions.items()}
    held = {k:int(old.crosscheck(v)['strict'].sum()) for k,v in scores.items()}
    delta = max(float(abs(v-saved['base'][k]).max()) for k,v in scores.items())
    assert delta<=1e-6 and max(errors)<=1e-5 and len(attn)==2 and max(attn)<=1e-5
    obs = {('errors','identity'):(0,len(detail.ARMS)+len(q.ARMS)), ('errors','rows'):(0,len(rows)),
           ('max','suffix'):(max(errors),len(rows)), ('errors','signals'):(0,len(signals)),
           ('errors','fixtures'):(0,4), ('errors','transfer'):(0,len(donor)),
           ('errors','strict'):(0,len(held)), ('errors','addresses'):(0,8*len(rows)),
           ('errors','sets'):(0,len(opened)*4*len(rows)), ('max','attention'):(max(attn),len(attn)),
           ('max','reference'):(delta,sum(v.size for v in scores.values()))}
    return held,obs


def cost(name,rows):
    """Standalone per prompt and crossing. A transfer pays for its donor's search."""
    width,k = SHAPE[name]
    live = not name.startswith('Early')
    result = detail.cost('ChildRise4',rows)
    if not live:
        result = dict.fromkeys(result,0)
        result.update(q.cost('Early4',rows))
        result.update(expanded_total=result['expanded'],
                      encoded_messages=9*result['expanded']/64,
                      decoded_messages=9*result['expanded']/64)
    ranked = result['expanded']-width+1 if live else 0
    result.update(ranked_spans=ranked,span_terms=ranked*width,
                  span_sum_adds=ranked*(width-1),start_comparisons=k*(ranked-1) if live else 0,
                  exact_read_bytes=1024*k*width,address_bytes=2*k,
                  transfer_table_bytes_per_story=2 if 'Transfer' in name else 0)
    result['read_bytes'] = (result['root_bytes']+result['extra_read_bytes']+
                            result['exact_read_bytes']+result['address_bytes'])
    return result


def protocol(rows,width=old.WIDTH):
    """One batched pass reusing precomputed Child signals. Exclude setup and verification."""
    n = len(rows)
    c = sum(r['cut'] for r in rows)
    roots = 2*c//64
    lower,upper = 8*n,8*n*len(ARMS)
    exact = sum(w*k for w,k in SHAPE.values())
    starts = sum(k for _,k in SHAPE.values())
    four,wide = c-3*n,c-15*n
    return dict(prompts=4*n,stories=n,width=width,lower_sequences=lower,upper_sequences=upper,
                dense_head_pairs=(lower+upper)*4*width*(width+1),
                dense_projection_macs=(24*lower+25*upper)*256**2*width,
                encoded_roots=roots,encoded_messages=9*roots,decoded_messages=9*roots,
                codec_projection_macs=9*roots*(65+80)*256**2,codec_head_pairs=18*roots*4*64,
                raw_staged_bytes=2*c*1024,decoded_root_staged_bytes=2*c*1024,
                root_payload_bytes=roots*1024,child_payload_bytes=0,
                exact_reload_bytes=4*n*exact*1024,signal_tables=4*n,cpu_signal_bytes=4*128*c,
                ranked_spans=4*(four+wide),span_sum_adds=4*(3*four+15*wide),
                start_comparisons=4*(16*(four-n)+(wide-n)),transfer_table_bytes=2*n,
                address_bytes=2*4*n*starts,logits_to_cpu_bytes=upper*4*256*4,
                logits_to_device_bytes=upper*4*256*4,scores_to_cpu_bytes=upper*8,
                query_causal_pairs=0,query_rectangle_pairs=0,provisional_pairs=0,
                router_projection_macs=0,scorer_macs=0,provisional_attention_macs=0,
                routine_nlogn=False)


def describe(rows,values,opened):
    """Coverage concerns the union. A name can cross neighboring reads."""
    first = np.asarray([r['first'] for r in rows])
    lengths = np.asarray([len(r['pair'][0].encode()) for r in rows])
    offsets = opened-first[:,None,None,None]
    overlap = ((offsets>=0)&(offsets<lengths[:,None,None,None])).sum(-1)
    full = overlap==lengths[:,None,None]
    all_four = full.all((1,2))
    page = opened<64
    strict = values['strict']
    loc = dict(total=int(full.sum()),crossings=full.sum(0).tolist(),all_four=int(all_four.sum()),
               any_four=int(full.any((1,2)).sum()),any_overlap=int((overlap>0).sum()),
               strict_despite_miss=int((strict&~all_four).sum()),
               strict_without_overlap=int((strict&~overlap.any((1,2))).sum()),
               changes_with_recent=int((opened[:,:,0]!=opened[:,:,1]).any(-1).sum()),
               first_page_positions=int(page.sum()),first_page_crossings=int(page.any(-1).sum()),
               only_first_page=int(page.all(-1).sum()),start_zero=int((opened[...,0]==0).sum()))
    subsets = {}
    for k,mask in dict(zero=first==0,at48=first==48,other=(first!=0)&(first!=48),late=first>=64).items():
        subsets[k] = dict(n=int(mask.sum()),strict=int(strict[mask].sum()),all_four=int(all_four[mask].sum()))
    return dict(old.summary(values),coverage=loc,subsets=subsets),all_four


def decision(values,full,groups):
    n = len(values['Oracle4']['strict'])
    assert sorted(i for g in groups for i in g)==list(range(n))
    assert all(len(g) in (2,3) for g in groups)
    draws = np.random.default_rng(222).integers(0,len(groups),(5000,len(groups)))
    sizes = np.array([len(g) for g in groups])[draws].sum(1)
    def paired(a,b):
        diff = a.astype(int)-b.astype(int)
        gains = np.asarray([diff[g].sum() for g in groups])
        rates = gains[draws].sum(1)/sizes
        return dict(gain=float(diff.mean()),ci=np.percentile(rates,[2.5,97.5]).tolist(),
                    won=int((diff>0).sum()),lost=int((diff<0).sum()),shared=int((a&b).sum()))
    contrasts = {}
    for b in BUDGETS:
        main = 'ChildRise'+str(b)
        controls = [f'Early{b}',f'ChildTransferRise{b}']
        if b>4:
            controls.append(f'ChildRise{b//2}')
        if b>8:
            controls.append('ChildRise4')
        if b==16:
            controls.append('Window16')
        for other in controls:
            contrasts[main+'-'+other] = dict(strict=paired(values[main]['strict'],values[other]['strict']),
                                             covered=paired(full[main],full[other]))
    checks = {}
    oracle = int(values['Oracle4']['strict'].sum())
    effect = float(np.median(values['Oracle4']['memory']))
    for name in ARMS:
        count = int(values[name]['strict'].sum())
        close = 5*count>=4*oracle
        influence = bool(np.median(values[name]['memory'])>=.8*effect)
        checks[name] = dict(count=close,influence=influence,fraction=count/oracle if oracle else None,
                            practical=close and influence)
    primary = [contrasts['ChildRise16-'+k]['strict'] for k in ('Early16','ChildTransferRise16')]
    status = 'negative' if any(d['gain']<=0 for d in primary) else (
        'success' if all(d['ci'][0]>0 for d in primary) else 'inconclusive')
    return dict(decision=status,checks=checks,contrasts=contrasts)


def answer(models,roots,rows,ids,starts,verify):
    output = {k:[] for k in ARMS}
    for i in range(0,len(rows),2):
        sl = slice(i,i+2)
        batch,x = rows[sl],ids[sl]
        estimate,_,archive = q.prompt(models,roots,x,detail.layout(batch))
        raw = [v[:,:r['cut']] for v,r in zip(archive,batch,strict=True)]
        h = old.lower(models[0],x)
        for name in ARMS:
            states = memory(estimate,raw,starts[name][sl],SHAPE[name][0],h,verify)
            z = q.logits(models[0],states,h,batch,verify)
            assert z.isfinite().all()
            output[name].append(z.cpu().numpy())
    return {k:np.concatenate(v) for k,v in output.items()}


def same_answers(opened,arrays):
    matches = 0
    for i,a in enumerate(ARMS):
        for b in ARMS[:i]:
            if opened[a].shape!=opened[b].shape:
                continue
            common_set = (opened[a]==opened[b]).all(-1)
            if common_set.any():
                np.testing.assert_array_equal(arrays[a][common_set],arrays[b][common_set])
                matches += int(common_set.sum())
    return matches


def evaluate(out,models,roots,rows,ids,saved,verify):
    # Freeze every choice before exposing a candidate or scoring any answer.
    cuts = [r['cut'] for r in rows]
    starts,opened = choose(saved['signal'],cuts,saved['donor'])
    check_starts(starts,saved['anchors'])
    logits = answer(models,roots,rows,ids,starts,verify)
    equal = same_answers(opened,logits)
    values = {k:old.crosscheck(saved['base'][k]) for k in REFERENCES}
    references = {k:old.summary(v) for k,v in values.items()}
    full,stats = {},{}
    for name,z in logits.items():
        scores = old.score(torch.as_tensor(z,device=ids.device),ids,rows)
        np.testing.assert_allclose(scores,old.reference_scores(torch.from_numpy(z),rows),rtol=0,atol=1e-6)
        if name in KNOWN:
            np.testing.assert_allclose(scores,saved['base'][name],rtol=0,atol=1e-6)
        path = out/(name+'.npz')
        token = common.persist(path,dict(logits=z,scores=scores,addresses=starts[name]),verify)
        values[name] = old.crosscheck(scores)
        data,full[name] = describe(rows,values[name],opened[name])
        stats[name] = dict(data,rows=token,cost=cost(name,rows))
        print(name,data['strict'],data['coverage']['all_four'],data['memory']['median'],
              stats[name]['cost']['read_bytes'],flush=True)
    result = decision(values,full,saved['groups'])
    print('4 to 16',result['contrasts']['ChildRise16-ChildRise4']['strict'])
    return dict(rows=rows,signals=saved['signals'],results=stats,references=references,
                groups=saved['groups'],equal_answers=equal,protocol=protocol(rows,ids.size(-1)),**result)


@torch.no_grad()
def main(mode,out,cache,archive,prior,recipient,phrases,fixture,reference,recursive,history,query,index):
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    start = time.monotonic()
    info,models,roots,rows,ids,saved = bind(index,query,history,cache,archive,prior,recipient,
                                          phrases,fixture,reference,recursive)
    out.mkdir(exist_ok=True,parents=True)
    gate = out/'setup.json'
    if mode=='preflight':
        held,obs = admission_checks(models,roots,rows,ids,saved)
        assert held==KNOWN
        assert np.median(old.metrics(saved['base']['Oracle4'])['memory'])>0
        setup = dict(info,strict=held,observations=common.observations(SPEC,obs))
        admitted(setup,SPEC)
        write(gate,setup)
        print('admission',held,obs,flush=True)
        return
    verify = mode=='verify'
    setup = q.audit.load(gate)
    assert mode in ('run','verify') and all(setup[k]==v for k,v in info.items())
    assert setup['strict']==KNOWN
    admitted(setup,SPEC)
    obj = evaluate(out,models,roots,rows,ids,saved,verify)
    common.done(out,dict(setup=digest(gate),**obj),verify)
    print(obj['checks']['ChildRise16'],'seconds',round(time.monotonic()-start,2),flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
