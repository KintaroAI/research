"""F224. Reopen layer four after real history, then measure ordinary bytes."""
from collections import defaultdict
import math
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

import crossed
from crossed_graph import write, digest
import name_place as place

pin, shift, names, files = place.pin, place.shift, place.names, place.files
auto = pin.scoring
SPEC = files.HERE.parent/'tasks/00212-last-retry.json'
F219 = '40e38669e77b65902cad8fd54e4dbe4e850f392bd9070fa983aa14d30e356f72'
T, WINDOW, TILE, N = pin.T, pin.WINDOW, 32, 32
CONTROLS = {'Dense':'Dense','Base':'Key'}
REQUESTS = ('Last4','WideLast4','Ask4')
READERS = ('Dense','Base','Global','Wide')
SCHEDULE = ('Auto','Delay64')


def sliding(z):
    """32×672 tiles with overlapping raw K/V. No T×T score or mask."""
    b,t,h,_,d = z.shape
    if not t or t%TILE:
        raise ValueError('complete 32-query tiles required')
    q,k,v = z.transpose(1,2).unbind(3)
    def bank(y):
        padded = F.pad(y.reshape(b*h,t,d),(0,0,WINDOW,0))
        return padded.unfold(1,WINDOW+TILE,TILE).transpose(-1,-2)
    key = (torch.arange(0,t,TILE,device=z.device)[:,None,None]+
           torch.arange(-WINDOW,TILE,device=z.device))
    lag = torch.arange(t,device=z.device).view(-1,TILE,1)-key
    valid = (key>=0)&(lag>=0)&(lag<WINDOW)
    query = q.reshape(b*h,t//TILE,TILE,d)
    out = F.scaled_dot_product_attention(query,bank(k),bank(v),attn_mask=valid[None])
    return out.reshape(b,h,t,d).transpose(1,2).flatten(2)


def forward(model,tokens,arm):
    if arm in CONTROLS:
        return pin.Reader(model,arm)(tokens)
    if arm not in ('Global','Wide',*SCHEDULE) or getattr(model,'branch_arm',None)!='Key':
        raise ValueError(arm)
    assert model.order is model.inv is None and len(model.layers)==4
    x = model.embed(tokens)+crossed.sinusoid(model.width,tokens.device)[:tokens.size(1)]
    for i in range(3):
        x = model.layers[i](x,model.kind)
    last = model.layers[3]
    z = last.qkv(last.norm1(x)).unflatten(-1,(-1,3,64))
    if arm=='Global':
        y = crossed.attend(z,'dense')
    elif arm=='Wide':
        y = sliding(z)
    else:
        # Qualification only. For all-window scoring, select rows of Global.
        y = auto.access(z,pin.branch_tree.attend(z,'Key'),auto.schedule(tokens,arm))
    x = x+last.out(y)
    x = x+last.down(F.gelu(last.up(last.norm2(x)),approximate='tanh'))
    return F.linear(model.norm(x),model.embed.weight)


def archive(path,spec):
    info = files.load(path/'setup.json')
    assert digest(spec)==info['spec_sha256']
    assert files.load(spec)['plan_sha256']==digest(spec.with_suffix('.md'))
    assert info['code']==files.sources(*info['code'])
    pin.audit219.admitted(info,files.load(spec))
    verified = files.load(path/'verified.json')
    assert digest(path/'verified.json')==digest(path/'scores.json')
    assert verified['setup']==digest(path/'setup.json')
    return info,verified


def references(early,late,meta,streams):
    assert digest(early/'verified.json')==F219
    before,prior = archive(early,pin.SPEC)
    after,matched = archive(late,place.SPEC)
    assert all(meta[k]==before[k] for k in ('checkpoints','training'))
    assert all(after[k]==v for k,v in meta.items())
    refs = {}
    for s in shift.SEEDS:
        control,original,drift = {},{},{}
        for tag in (*CONTROLS,*REQUESTS):
            saved = prior['results'][s][tag]
            path = early/f'{s}-{tag}.npz'
            assert saved['sha']==digest(path)
            with np.load(path) as data:
                letters = data['letters']
                pin.audit219.schedule(data['positions'],streams['Early'][0],tag)
            original[tag] = letters.sum(-1)/math.log(2)
            for g,sl in shift.GAPS.items():
                assert pin.describe(letters[sl],streams['Early'][0][sl])==saved[g]
            if tag in CONTROLS:
                archived = matched['records'][CONTROLS[tag]+'-'+s]
                for view in ('Early','Late'):
                    entry = archived[view]
                    score = np.array(entry['scores'])
                    assert score.shape==(256,2,2) and np.isfinite(score).all()
                    for g,sl in shift.GAPS.items():
                        assert entry[g]==shift.describe(score[sl],streams[view][0][sl])
                    if view=='Late':
                        control[tag] = score
                    else:
                        drift[tag] = {g:pin.drift(score[sl],original[tag][sl]) for g,sl in shift.GAPS.items()}
        refs[s] = control,original,drift
    return refs


def bind(cache,prior,recall,root,placement,early,late):
    assert files.load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    meta,models,_,streams = place.bind(cache,prior,recall,root,placement)
    refs = references(early,late,meta,streams)
    raw = np.fromfile(cache/'report.bin',np.uint8)[256*T:288*T+1]
    windows = torch.as_tensor(raw,device='cuda',dtype=torch.long).unfold(0,T+1,T)
    assert windows.shape==(N,T+1) and auto.T==T and auto.N==N
    meta.update(place_spec=meta['spec_sha256'],spec_sha256=digest(SPEC),
                reference=digest(late/'verified.json'),original=F219,
                report=digest(cache/'report.bin'),fixture=digest(prior/'setup.json'),
                recall=digest(recall/'verified.json'),placement=digest(placement/'setup.json'))
    meta['code'].update(files.sources('last_retry','audit224','prompt_auto','audit216','search_reader',
                                      'prompt_retry','crossed','branch_tree','audit217'))
    rows,x = streams['Late']
    return meta,models,refs,rows,x.cuda(),windows


def schedules(windows):
    x = windows[:,:-1]
    return {tag:auto.schedule(x,tag).cpu().numpy() for tag in SCHEDULE}


def qualification(models,refs,rows,ids,windows):
    tests = defaultdict(list)
    tests['archive'] = [0]*len(models)
    for tag,p in schedules(windows).items():
        independent = auto.audit216.online(windows[:,:-1].cpu().numpy(),auto.DELAYS[tag])
        tests['schedule'].extend(np.any(independent!=p,axis=1).astype(int))

    def compare(selected,parallel,base,active):
        tests['parallel'].append(float((selected-parallel).abs()[active].max()))
        tests['untouched'].append(float((selected-base).abs()[~active].max()))

    def suffix(z,read,x,cut):
        keep = torch.arange(x.size(1),device=x.device)<cut
        delta = (z-read(torch.where(keep,x,(x+41)%256))).abs().amax(-1)
        tests['future'].append(float(delta[keep].max()))
        tests['changed'].append(float(delta[~keep].max()))

    for s in shift.SEEDS:
        m = models['Key-'+s]
        control = refs[s][0]
        for gap,sl in shift.GAPS.items():
            tests['dense'].append(pin.retry.src.pairs(control['Dense'][sl]).sum())
            pilot = [next(i for i in range(sl.start,sl.stop)
                          if (rows[i]['pair'][0][0]==rows[i]['pair'][1][0])==same)
                     for same in (True,False)]
            pair = [rows[i] for i in pilot]
            inputs = ids[pilot]
            tokens = inputs.flatten(0,2).long()
            for tag,model in CONTROLS.items():
                score = names.probe.score(models[model+'-'+s],pair,inputs,device=inputs.device)
                tests['matched'].append(float(abs(score-control[tag][pilot]).max()))
            base = m(tokens)
            first = tokens.new_tensor(pin.signals(pair)).repeat_interleave(4)[:,None]
            lag = torch.arange(T,device=tokens.device)-first
            active = (lag>=0)&(lag<4)
            for tag in REQUESTS:
                def request(direct=False):
                    return pin.Reader(m,tag,pin.signals(pair),direct)
                z = request()(tokens)
                for j in range(4):
                    suffix(z,request(),tokens,first+1+j)
                direct = request(True)(tokens)
                tests['prefix'].append(float((direct-z).abs()[active].max()))
                if tag!='Ask4':
                    parallel = forward(m,tokens,'Global' if tag=='Last4' else 'Wide')
                    compare(z,parallel,base,active)
                    del parallel
                score = auto.score_names(request(),pair,inputs)[0].sum(-1)/math.log(2)
                other = names.audit.log_scores(request(),pair,inputs.cpu().numpy(),False,inputs.device)
                tests['names'].append(float(abs(score-other).max()))
                del direct,z
            del base
        x = windows[:1,:-1]
        all_outputs = {}
        for tag in READERS:
            model = models[CONTROLS.get(tag,'Key')+'-'+s]
            z = all_outputs[tag] = forward(model,x,tag)
            tests['ordinary'].append(auto.text.check_score(z[0],windows[0,1:]))
            if tag in ('Global','Wide'):
                suffix(z,lambda a:forward(model,a,tag),x,x.new_tensor([[T//2+11]]))
        for tag in SCHEDULE:
            pos = auto.schedule(x,tag)
            active = torch.zeros_like(x,dtype=torch.bool)
            active[0,pos[0,pos[0]>=0]] = True
            compare(forward(m,x,tag),all_outputs['Global'],all_outputs['Base'],active)
        print('Checked',s,flush=True)
    return shift.observations(files.load(SPEC),tests)


def decision(results,draws):
    report = {}
    for s in shift.SEEDS:
        summary = report[s] = {}
        for gap,sl in shift.GAPS.items():
            scores = {k:np.asarray(v['scores'])[sl] for k,v in results[s].items()}
            target = scores['Last4']
            n = int(pin.retry.src.pairs(target).sum())
            d = int(pin.retry.src.pairs(scores['Dense']).sum())
            assert d>0
            item = dict(last=n,dense=d,fraction=n/d,cost={})
            for tag in ('Base','Dense','WideLast4','Ask4'):
                item[tag] = shift.paired(target,scores[tag],draws)
                delta = (scores[tag]-target).diagonal(axis1=1,axis2=2).mean(1)
                ci = np.percentile(delta[draws].mean(1),[2.5,97.5])
                item['cost'][tag] = dict(delta_bits=float(delta.mean()),ci=ci.tolist())
            item['passed'] = 5*n>=4*d and item['Base']['ci'][0]>0
            summary[gap] = item
    passed = all(v['passed'] for start in report.values() for v in start.values())
    return dict(starts=report,decision='success' if passed else 'negative')


def names_trial(model,s,refs,rows,ids,out,draws,previous):
    controls,early,drift = refs
    scores = dict(controls)
    detail = {}
    for tag in REQUESTS:
        saved = previous['requests'][s][tag] if previous else None
        item,raw = pin.trial(model,tag,rows,ids,out/f'{s}-{tag}.npz',saved)
        detail[tag] = item
        scores[tag] = raw
    entries = {}
    for tag,score in scores.items():
        timing = detail[tag]['timing'] if tag in REQUESTS else None
        entries[tag] = shift.record(rows,score,timing,dict(scores=early[tag]),draws)
        print(s,tag,*[(u['both'],round(u['correct_bits'],4))
                      for u in (entries[tag]['medium'],entries[tag]['far'])],flush=True)
    return entries,detail,drift


def text_trial(model,arm,windows,path,saved):
    def collect():
        scores = []
        for w in windows:
            z = forward(model,w[None,:-1],arm)[0]
            y = w[1:]
            if saved:
                raw = z.double()
                bpb = (raw.logsumexp(-1)-raw.gather(-1,y[:,None]).squeeze(-1))/math.log(2)
                scores.append(torch.stack((bpb,z.argmax(-1)!=y),-1))
            else:
                scores.append(auto.text.score(z,y))
        return torch.stack(scores).cpu().numpy()
    if saved:
        assert saved['sha']==digest(path)
        check = collect()
        values = np.load(path)
        np.testing.assert_allclose(values[:,:,0],check[:,:,0],rtol=0,atol=.0001)
        np.testing.assert_array_equal(values[:,:,1],check[:,:,1])
        timing = saved['timing']
    else:
        forward(model,windows[:1,:-1],arm)
        values,timing = auto.timed(collect)
        np.save(path,values)
    assert values.shape==(N,T,2) and np.isfinite(values).all()
    return values,dict(timing=timing,sha=digest(path))


def text_stats(arrays,paths,tokens):
    masks = auto.text_groups(tokens,paths['Auto'])
    masks['delayed'] = auto.text_groups(tokens,paths['Delay64'])['automatic']
    data = dict(arrays)
    for tag,mask in [('Auto',masks['automatic']),('Delay64',masks['delayed'])]:
        data[tag] = np.where(mask[:,:,None],data['Global'],data['Base'])
    draws = np.random.default_rng(224).integers(0,len(tokens),(5000,len(tokens)))
    stats,comparisons = {},{}
    baseline = data['Base'][:,:,0].astype(float)
    for tag,raw in data.items():
        stats[tag] = auto.ordinary(raw,masks)
        delta = (raw[:,:,0]-baseline).mean(1)
        ci = np.percentile(delta[draws].mean(1),[2.5,97.5])
        comparisons[tag] = dict(delta_bpb=float(delta.mean()),ci=ci.tolist(),
                                improved=int((delta<0).sum()))
    return stats,comparisons


def work(rows,paths):
    """Charges are per head, per 8192-byte row unless a total is indicated."""
    native = pin.work(rows)
    regular = {k:native[k] for k in ('Key','Dense')}
    requests = {tag:native[tag] for tag in REQUESTS}
    k,d = (regular[tag]['allocated'] for tag in ('Key','Dense'))
    wide = dict(legal=T*WINDOW-WINDOW*(WINDOW-1)//2,allocated=T*(WINDOW+TILE))
    gate = auto.routine(T)['gated']
    text = dict(Base=4*k,Dense=4*d,Global=3*k+d,Wide=3*k+wide['allocated'])
    actual = sum(text.values())
    extra = {}
    for tag,pos in paths.items():
        extra[tag] = auto.counts(pos,paths['Auto'],T)
        text[tag] = 4*k+gate['allocated']
    return dict(regular=regular,requests=requests,wide=wide,gate=gate,gate_totals=extra,
                text_allocated=text,actual_text_allocated=actual,
                name_allocated={tag:4*k+w['layers']*w['allocated'] for tag,w in requests.items()},
                kv_bytes_layer_four=native['kv_fp32_bytes_all_layers']//4,
                kv_bytes_all=native['kv_fp32_bytes_all_layers'],kv_bytes_window=WINDOW*2*256*4)


@torch.inference_mode()
def main(mode,out,*args):
    if not __debug__:
        raise RuntimeError('verification requires assertions')
    evidence,models,refs,rows,ids,windows = bind(*args)
    out.mkdir(exist_ok=True,parents=True)
    path = out/'setup.json'
    if mode=='preflight':
        checks = qualification(models,refs,rows,ids,windows)
        print(checks)
        write(path,dict(**evidence,observations=checks))
        return
    assert mode in ('run','verify')
    setup = files.load(path)
    assert all(setup[k]==v for k,v in evidence.items())
    pin.audit219.admitted(setup,files.load(SPEC))
    replay = mode=='verify'
    previous = files.load(out/'scores.json') if replay else None
    draws = np.random.default_rng(224).integers(0,128,(5000,128))
    paths = schedules(windows)
    trace = out/'routes.npz'
    if replay:
        with np.load(trace) as f:
            for tag,pos in paths.items():
                np.testing.assert_array_equal(f[tag],pos)
    else:
        np.savez(trace,**paths)
    results,requests,drift,text,runs,changes = {},{},{},{},{},{}
    for s in shift.SEEDS:
        results[s],requests[s],drift[s] = names_trial(models['Key-'+s],s,refs[s],
                                                     rows,ids,out,draws,previous)
        arrays,runs[s] = {},{}
        for tag in READERS:
            model = models[CONTROLS.get(tag,'Key')+'-'+s]
            prior = previous['runs'][s][tag] if previous else None
            arrays[tag],runs[s][tag] = text_trial(model,tag,windows,out/f'{s}-{tag}.npy',prior)
        text[s],changes[s] = text_stats(arrays,paths,windows[:,:-1].cpu().numpy())
        print(s,{k:round(v['all']['bpb'],7) for k,v in text[s].items()},flush=True)
    output = dict(setup=digest(path),results=results,requests=requests,drift=drift,
                  text=text,changes=changes,runs=runs,traces=digest(trace),
                  summary=decision(results,draws),work=work(rows,paths))
    if replay:
        assert previous==output
    write(out/('verified.json' if replay else 'scores.json'),output)
    print(mode,output['summary'])


if __name__=='__main__':
    torch.use_deterministic_algorithms(True)
    with pin.old.pilot.native.native():
        main(sys.argv[1],*map(Path,sys.argv[2:]))
