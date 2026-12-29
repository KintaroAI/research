"""F225. Keep F214 Bridge intact except for four requested final-layer reads."""
from collections import defaultdict
from contextlib import ExitStack
from functools import partial
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

import bridge_long as trained
from crossed_graph import write, digest
import last_retry as last
import local_span

pin,shift,names,files = last.pin,last.shift,last.names,last.files
SPEC = files.HERE.parent/'tasks/00213-bridge-retry.json'
ARMS = ('Base','Last4')
T = pin.T


def check_bridge(m):
    if (getattr(m,'bridge_arm',None)!='Bridge' or m.branch_arm!='Key' or m.wide_layer!=4
            or len(m.layers)!=4 or m.kind!='tree' or m.order is not None or m.inv is not None):
        raise ValueError('expected three native Key layers and one wide final layer')
    for block in m.layers[:3]:
        assert block.forward.__func__ is pin.branch_tree._forward and block.branch_arm=='Key'
    top = m.layers[3]
    assert top.forward.__func__ is trained.bridge.exact and top.prior==4
    assert all(len(b.qkv._forward_hooks)==1 for b in m.layers)


class Reader:
    """One caller-supplied query per story, shared across all four continuations."""
    def __init__(self,model,arm,signals=(),direct=False):
        check_bridge(model)
        if arm not in ARMS or (arm=='Base' and signals):
            raise ValueError('expected Base without a request or Last4 with one')
        self.model,self.arm,self.direct = model,arm,direct
        self.index = 0
        if arm=='Last4':
            if not signals or min(signals)<0 or max(signals)+4>T:
                raise ValueError('outside the native stream')
            self.starts = torch.tensor(signals,device=model.embed.weight.device).repeat_interleave(4)

    def __call__(self,tokens,erase=False):
        assert not erase
        b,t = tokens.shape
        if self.arm=='Base':
            self.positions = tokens.new_empty((b,0))
            return self.model(tokens)
        begin = self.starts[self.index:self.index+b]
        self.index += b
        if len(begin)!=b:
            raise ValueError('request stream exhausted')
        self.positions = begin[:,None]+torch.arange(4,device=tokens.device)
        layer = self.model.layers[-1]
        projections = []

        def observe(module,args,projected):
            # F151 normalization is registered first. Do not change that result.
            projections.append(projected.unflatten(-1,(-1,3,64)))

        def replace(module,args):
            # The input to the output projection is F214's real local_span.
            # Scatter only the four requested raw reads into that context.
            assert len(projections)==1
            return (pin.retry.access(projections.pop(),args[0],begin,4,self.direct),)

        with layer.qkv.register_forward_hook(observe), layer.out.register_forward_pre_hook(replace):
            logits = self.model(tokens)
        assert not projections
        return logits


def restore(root,seed,setup,rows):
    label = f'Bridge-{seed}'
    assert label in setup['records']
    build = partial(trained.bridge.model,layer=setup['layer'])
    with patch.object(pin.old.op,'model',build):
        identity,m,medium = pin.restore(root,seed,'Bridge',setup)
    check_bridge(m)
    scope = files.load(root/(label+'-scope-verified.json'))
    raw = root/(label+'-scope.json')
    assert scope['checkpoint']==identity['weights'] and scope['saved']==digest(raw)
    assert scope==dict(files.load(raw),saved=digest(raw))
    identity.update(scope=scope['saved'],scope_verified=digest(root/(label+'-scope-verified.json')))
    baseline = []
    for group,sl in shift.GAPS.items():
        item = medium if group=='medium' else scope['far']
        values = np.asarray(item['scores'])
        assert values.shape==(128,2,2) and np.isfinite(values).all()
        assert item['measure']==names.measure(values,rows[sl])
        baseline.append(values)
    return identity,m,np.concatenate(baseline)


def bind(cache,prior,recall,original,bridge,layout,reference):
    assert files.load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    evidence,models,_,streams = last.place.bind(cache,prior,recall,original,layout)
    meta,control = last.archive(reference,last.place.SPEC)
    assert all(meta[k]==v for k,v in evidence.items())
    cfg = files.load(bridge/'setup.json')
    source = files.load(original/'setup.json')
    spec = files.load(trained.SPEC)
    assert cfg['spec_sha256']==digest(trained.SPEC) and spec['plan_sha256']==digest(trained.SPEC.with_suffix('.md'))
    assert shift.admitted(spec,cfg['observations'])
    assert cfg['driver']==digest(Path(trained.__file__))
    assert cfg['layer']==4 and 'Bridge' in cfg['active']
    assert cfg['lanes']['Bridge']==trained.bridge.layout('Bridge',T)
    assert '4090' in cfg['device']['name'] and cfg['torch']==str(torch.__version__)
    assert cfg['comparison']==evidence['training']==pin.F202
    assert cfg['prior']==digest(prior/'verified.json') and cfg['recall']==digest(recall/'verified.json')
    assert cfg['source']==files.sources(*cfg['source']) and cfg['core']==files.sources(*cfg['core'])
    assert cfg['core']==source['sources'] and cfg['draws']==source['draws'] and cfg['rate']==source['rate']
    assert all(cfg['source'][k]==v for k,v in source['source'].items())
    for k in ('Dense','Key'):
        assert cfg['controls'][k]==evidence['checkpoints'][k+'-1461']['verification']
    checkpoints,readers,earlier,dense = {},{},{},{}
    rows,x = streams['Late']
    for s in shift.SEEDS:
        checkpoints[s],readers[s],earlier[s] = restore(bridge,int(s),cfg,streams['Early'][0])
        label = 'Dense-'+s
        readers[label] = models[label]
        anchor = control['records'][label]['Late']
        values = dense[s] = np.asarray(anchor['scores'])
        assert values.shape==(256,2,2) and np.isfinite(values).all()
        for gap,sl in shift.GAPS.items():
            assert anchor[gap]==shift.describe(values[sl],rows[sl])
    evidence.update(place_spec=evidence['spec_sha256'],spec_sha256=digest(SPEC),
                    reference=digest(reference/'verified.json'),bridge=digest(bridge/'setup.json'),
                    weights=checkpoints,layout=digest(layout/'setup.json'),report=digest(cache/'report.bin'),
                    fixture=digest(prior/'setup.json'),recall=cfg['recall'])
    evidence['code'].update(files.sources(*cfg['source'],*cfg['core'],'bridge_retry','audit225',
                                          'bridge_long','last_retry','prompt_retry','prompt_auto',
                                          'audit216','audit217','audit219'))
    return evidence,readers,earlier,dense,streams['Early'],(rows,x.cuda())


def geometry(rows):
    """Is the entire raw spelling visible at every scored candidate query?"""
    audit = []
    for r in rows:
        start = r['first']
        width = len(r['pair'][0])
        assert r['target']==start+width+r['gap']
        boundaries = [max(0,(q//128-4)*128) for q in range(r['target']-1,r['target']+width-1)]
        if 256<=r['gap']<=511:
            ok = max(boundaries)<=start
        elif r['gap']>=640:
            ok = min(boundaries)>=start+width
        else:
            raise ValueError('unknown gap')
        audit.append(int(not ok))
    return audit


def capture(reader,tokens):
    """Transient audit of all four normalized Q/K/V tensors on the two pilots."""
    qkv = []
    def observe(module,args,x):
        qkv.append(x)
    with ExitStack() as stack:
        for layer in reader.model.layers:
            stack.enter_context(layer.qkv.register_forward_hook(observe))
        output = reader(tokens)
    assert len(qkv)==4
    return output,qkv


def check_pilot(m,unit,x,tests):
    tokens = x.flatten(0,2).long()
    starts = pin.signals(unit)
    t = tokens.size(1)
    q = torch.arange(t,device=tokens.device)
    first = tokens.new_tensor(starts).repeat_interleave(4)[:,None]
    active = (q>=first)&(q<first+4)
    def build(arm,direct=False):
        return Reader(m,arm,starts if arm=='Last4' else (),direct)

    base,before = capture(build('Base'),tokens)
    instance = build('Last4')
    requested,after = capture(instance,tokens)
    pin.audit219.schedule(instance.positions.cpu().numpy(),unit,'Last4')
    tests['projections'].extend(int(not torch.equal(a,b)) for a,b in zip(before,after,strict=True))
    del before,after
    tests['untouched'].append(float((requested-base).abs()[~active].max()))
    dense = last.forward(m,tokens,'Global')
    tests['parallel'].append(float((requested-dense).abs()[active].max()))
    direct = build('Last4',True)(tokens)
    tests['direct'].append(float((requested-direct).abs()[active].max()))
    del dense,direct
    for arm,original in zip(ARMS,(base,requested),strict=True):
        for j in range(4):
            safe = q<first+j+1
            edit = torch.where(safe,tokens,(tokens+41)%256)
            delta = (original-build(arm)(edit)).abs().amax(-1)
            tests['future'].append(float(delta[safe].max()))
            tests['visible'].append(float(delta[~safe].max()))
        score = pin.scoring.score_names(build(arm),unit,x)[0].sum(-1)/math.log(2)
        check = names.audit.log_scores(build(arm),unit,x.cpu().numpy(),False,tokens.device)
        tests['scores'].append(float(abs(score-check).max()))


def qualify(readers,earlier,dense,early,late):
    tests = defaultdict(list)
    rows,x = late
    tests['geometry'] = geometry(rows)
    drifts,raw = {},{}
    for s in shift.SEEDS:
        m = readers[s]
        check_bridge(m)
        tests['archive'].append(0)
        native = names.probe.score(m,*early,device=x.device)
        raw[s] = native.tolist()
        drifts[s] = {}
        for gap,sl in shift.GAPS.items():
            d = drifts[s][gap] = pin.drift(native[sl],earlier[s][sl])
            tests['changes'].append(d['flips'])
            tests['drift'].append(d['mean'])
            tests['dense'].append(pin.retry.src.pairs(dense[s][sl]).sum())
            ix = [next(i for i in range(sl.start,sl.stop)
                       if (rows[i]['pair'][0][0]==rows[i]['pair'][1][0])==same)
                  for same in (True,False)]
            pilot = [rows[i] for i in ix]
            ref = names.probe.score(readers['Dense-'+s],pilot,x[ix],device=x.device)
            tests['matched'].append(float(abs(ref-dense[s][ix]).max()))
            check_pilot(m,pilot,x[ix],tests)
        print('Checked Bridge',s,drifts[s],flush=True)
    return dict(drifts=drifts,early=raw,observations=shift.observations(files.load(SPEC),tests))


def describe(scores,rows):
    rec = dict(scores=scores.tolist())
    for gap,sl in shift.GAPS.items():
        data,group = scores[sl],rows[sl]
        same = np.array([r['pair'][0][0]==r['pair'][1][0] for r in group])
        prior = np.array([any(r['prefix_counts']) for r in group])
        flags = dict(same=same,different=~same,prior=prior,clear=~prior)
        split = {k:shift.describe(data[f],[r for r,keep in zip(group,f) if keep]) for k,f in flags.items()}
        rec[gap] = dict(shift.describe(data,group),splits=split)
    return rec


def decision(results):
    draws = np.random.default_rng(225).integers(0,128,(5000,128))
    def contrast(delta):
        ci = np.percentile(delta[draws].mean(1),[2.5,97.5])
        return dict(delta_bits=float(delta.mean()),ci=ci.tolist())
    starts = {}
    for s in shift.SEEDS:
        record = starts[s] = {}
        for gap,sl in shift.GAPS.items():
            raw = {tag:np.asarray(v['scores'])[sl] for tag,v in results[s].items()}
            totals = {tag:int(pin.retry.src.pairs(x).sum()) for tag,x in raw.items()}
            treatment,base,dense = (totals[t] for t in ('Last4','Base','Dense'))
            assert dense>0
            item = record[gap] = dict(last=treatment,base=base,dense=dense,
                                      fraction=treatment/dense,cost={})
            for label in ('Base','Dense'):
                item[label] = shift.paired(raw['Last4'],raw[label],draws)
                # Signed cost difference in bits. Lower is better.
                delta = raw[label]-raw['Last4']
                item['cost'][label] = dict(
                    correct=contrast(delta.diagonal(axis1=1,axis2=2).mean(1)),
                    foil=contrast(delta[:,:,::-1].diagonal(axis1=1,axis2=2).mean(1)))
            if gap=='far':
                gates = dict(recall=5*treatment>=4*dense,gain=item['Base']['ci'][0]>0,
                             cost=item['cost']['Base']['correct']['delta_bits']<0)
            else:
                gates = dict(preserve=treatment+5>=base)
            item.update(gates=gates,passed=all(gates.values()))
    ok = {g:all(record[g]['passed'] for record in starts.values()) for g in shift.GAPS}
    def label(passed):
        return 'success' if passed else 'negative'
    return dict(starts=starts,far=label(ok['far']),medium=label(ok['medium']),
                decision=label(all(ok.values())))


def work(rows):
    """Charges per head, one input row. Cache totals include all four heads."""
    reference = pin.work(rows)
    key = reference['Key']
    window = local_span.cost(T,4)
    base = dict(legal_with_zeros=3*key['legal_with_zeros']+window['causal_slots'],
                allocated=3*key['allocated']+window['rectangle_per_head'])
    assert trained.bridge.layout('Bridge',T)==dict(causal=base['legal_with_zeros'],rectangle=base['allocated'])
    request = dict(reference['Last4'])
    groups = {}
    for gap,sl in shift.GAPS.items():
        subset = rows[sl]
        widths = [len(r['pair'][0]) for r in subset]
        effective = [sum(r['target']+i for i in range(n)) for r,n in zip(subset,widths,strict=True)]
        groups[gap] = dict(scored_pairs=float(np.mean(effective)),unscored_queries=4*len(subset)-sum(widths),
                           stories=len(subset),native_covers_all=len(subset) if gap=='medium' else 0)
    assert not any(geometry(rows))
    return dict(key_per_layer=key,window=window,Base=base,extra=request,groups=groups,
                Last4=dict(allocated=base['allocated']+request['allocated'],
                           legal_with_zeros={g:base['legal_with_zeros']+request[g] for g in shift.GAPS}),
                Dense=dict(allocated=4*T*T,legal=4*T*(T+1)//2),
                heads=4,sequences=4*len(rows),kv_bytes_layer_four=T*256*2*4,kv_bytes_window=640*256*2*4)


@torch.inference_mode()
def main(mode,out,*args):
    if not __debug__:
        raise RuntimeError('verification requires assertions')
    evidence,models,earlier,dense,early,late = bind(*args)
    out.mkdir(exist_ok=True,parents=True)
    path = out/'setup.json'
    if mode=='preflight':
        checks = qualify(models,earlier,dense,early,late)
        print(checks['observations'])
        write(path,dict(**evidence,**checks))
        return
    assert mode in ('run','verify')
    setup = files.load(path)
    assert all(setup[k]==v for k,v in evidence.items())
    pin.audit219.admitted(setup,files.load(SPEC))
    replay = mode=='verify'
    previous = files.load(out/'scores.json') if replay else None
    rows,x = late
    results,trials = {},{}
    for s in shift.SEEDS:
        m = models[s]
        control = np.asarray(setup['early'][s])
        if replay:
            raw = names.audit.log_scores(m,early[0],early[1].numpy(),False,x.device)
            np.testing.assert_allclose(raw,control,rtol=0,atol=.000001)
        for gap,sl in shift.GAPS.items():
            assert pin.drift(control[sl],earlier[s][sl])==setup['drifts'][s][gap]
        results[s],trials[s] = dict(Dense=describe(dense[s],rows)),{}
        for tag in ARMS:
            saved = previous['trials'][s][tag] if replay else None
            # Reuse the F219 paired scorer and its independent CPU replay.
            with patch.object(pin,'Reader',Reader):
                item,scores = pin.trial(m,tag,rows,x,out/f'{s}-{tag}.npz',saved)
            trials[s][tag] = item
            results[s][tag] = info = describe(scores,rows)
            print(s,tag,*[(info[g]['both'],round(info[g]['correct_bits'],4))
                          for g in shift.GAPS],round(item['timing']['seconds'],2),flush=True)
    obj = dict(setup=digest(path),results=results,trials=trials,summary=decision(results),work=work(rows))
    if replay:
        assert previous==obj
    write(out/('verified.json' if replay else 'scores.json'),obj)
    print(mode,obj['summary'])


if __name__=='__main__':
    torch.use_deterministic_algorithms(True)
    with pin.old.pilot.native.native():
        main(sys.argv[1],*map(Path,sys.argv[2:]))
