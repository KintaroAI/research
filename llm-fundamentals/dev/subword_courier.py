"""F440. Learn a message without access to the model that will later read it."""
from pathlib import Path
import gc
import sys

import numpy as np
import torch

import courier_panel as panel
import courier_model as net
import courier_train as train
import courier_score as score
import listener_adapter as bridge
import listener_score
import subword_lexmap as prior
from subword_common import HERE, bind, digest, fingerprint, load, observations, stream, write
from subword_countwords import store
from subword_listener import gpu, qualify_reader

SPEC = HERE.parent/'tasks/00428-subword-courier.json'
MODULES = prior.MODULES+['courier_model','courier_panel','courier_score','courier_train',
                         'subword_courier','test_subword_courier','audit440']


def sources(root):
    before,p,models,adapters,_,y,report,gate,s = prior.sources(root)
    corpus = p[257]
    q = root/'exp_00434/001_lexmap'
    c = load(q/'setup.json')
    r = load(q/'verified.json')
    assert r==load(q/'scores.json') and r['setup']==digest(q/'setup.json')
    assert all(c[k]==v for k,v in before.items())
    z = root/'exp_00430/001_trust'
    h = load(z/'verified.json')
    assert h==load(z/'scores.json') and h['setup']==digest(z/'setup.json')
    assert h['raw']==digest(z/'records.npz')
    cfg = bind(corpus,SPEC,MODULES)
    cfg.update(f434=digest(q/'verified.json'),f430=digest(z/'verified.json'),
               f428=before['f428'],f418=before['f418'],models=before['models'])
    with np.load(p[418]/'inputs.npz') as arc:
        packet = panel.panels(corpus,arc,z)
    np.testing.assert_array_equal(report,packet['base'])
    cfg['panel'] = {k:fingerprint(v) for k,v in packet.items()}
    return cfg,corpus,models,packet,adapters['B'],p[428]


def immutable(models,cfg):
    for name,lm in models.items():
        assert bridge.state(lm)==cfg['models'][name]
        assert all(p.grad is None and not p.requires_grad for p in lm.parameters())


@torch.no_grad()
def baseline(models,packet,native,peer):
    b = models['B']
    clean = gpu(packet['base'].astype('i8'))
    wire = net.pack('MeanB',models,None,clean[:,:16],1.)
    replay,_ = prior.forecast(b,native,wire,clean)
    with np.load(peer/'BB.npz') as z:
        for k,v in replay.items():
            np.testing.assert_array_equal(z[k],v,strict=True)
    margin = qualify_reader(b,gpu(packet['pilot'].astype('i8')))
    history = {}
    for panel_id in ('base','other'):
        rows = gpu(packet[panel_id].astype('i8'))
        ids = rows[:,:16]
        altered = net.damage(ids)
        assert torch.equal(ids[:,13:],altered[:,13:])
        assert (ids[:,:13]!=altered[:,:13]).any(1).all()
        good,bad = [listener_score.bits(bridge.score(b,b.table(seq),rows[:,16:24])).mean()
                    for seq in (ids,altered)]
        history[panel_id] = dict(bits=float(good),saving=float(bad-good))
        assert bad-good>=.02
    print('Full earliest-13 controls',history)
    return dict(pilot=margin,history=history)


def updates(models,x,y):
    lm = models['A']
    a = x[:256]
    scale = net.reference(lm,x)
    init,senders = {},{}
    for kind in net.WRITERS:
        model = net.fresh(kind,lm,scale)
        init[kind] = [bridge.state(model.writer),bridge.state(model.predict)]
        with torch.no_grad():
            msg = train.pilot_wire(kind,model,lm,a)
            changed = a.clone()
            changed[:,15:] = (changed[:,15:]+77)%10000
            other = train.pilot_wire(kind,model,lm,changed)
            assert msg.shape==(256,2,256) and msg.dtype==torch.float16
            assert torch.equal(msg[:,0],other[:,0]) and (msg[:,1]!=other[:,1]).any(1).all()
            assert torch.equal(msg[:,1],lm.table(a[:,15]).half())
            prior.causal(lm,model.predict,msg,a)
        ops = train.updates(kind,model,lm,a)
        value = train.update(ops,None,a,gpu(.0001),True).clone()
        assert torch.isfinite(value).all() and value[1]>0
        assert all(p.grad is not None and p.grad.norm()>0 for p in model.parameters())
        assert bridge.state(model.writer)!=init[kind][0] and bridge.state(model.predict)!=init[kind][1]
        model.zero_grad(set_to_none=True)
        senders[kind] = model.eval().requires_grad_(False).writer
        del ops,model
    assert init['Joint']==init['Predict']
    lm = models['B']
    sample = y[:256]
    starts = []
    for kind in net.READERS:
        writer = senders.get(kind)
        model = net.fresh(kind,lm)
        starts.append(bridge.state(model))
        rate = net.calibration(kind,models,writer,y)
        wire = net.pack(kind,models,writer,sample[:,:16],rate)
        assert torch.equal(wire[:,1],lm.table(sample[:,15]).half())
        prior.causal(lm,model.predict,wire,sample)
        ops = train.updates(kind,model,lm,sample,wire)
        value = train.update(ops,torch.arange(256,device='cuda'),sample,gpu(.0001),False).clone()
        assert torch.isfinite(value).all() and value[1]>0 and value[3]>0
        assert all(p.grad is not None and p.grad.norm()>0 for p in model.parameters())
        assert bridge.state(model)!=starts[-1]
        if writer is not None:
            assert all(p.grad is None and not p.requires_grad for p in writer.parameters())
        del ops,model
    assert len(set(starts))==1
    gc.collect()
    return dict(A=init,B=starts[0])


def qualify(cfg,models,corpus,packet,native,peer):
    cfg['baseline'] = baseline(models,packet,native,peer)
    score.decision_checks()
    x = stream(corpus,'train')
    a,b = (train.data(x,packet[k][:4096]) for k in panel.PHASES)
    cfg['updates'] = updates(models,a,b)
    counts = dict(stories=12288,writer=len(packet['writer']),listener=len(packet['listener']),
                  strict=1549,ending=6378,held=2350,frozen=8192,exchanged=512,history=12288,
                  gradients=7,gates=3,wire=256,causal=256)
    cfg['observations'] = observations(SPEC,{k:(0,v) for k,v in counts.items()})
    immutable(models,cfg)
    print('Qualified fixed readers, two writers, five listeners and the open panels')


def run(mode,out,corpus,cfg,models,packet,groups):
    verify = mode=='verify'
    refs = {k:gpu(packet[k].astype('i8')) for k in ('base','other','pilot')}
    raw,training,senders,writer_report = {},{},{},{}
    def save(k,entries):
        raw[k] = store(out,k,entries,verify)[0]
    stream_ids = stream(corpus,'train')
    x = train.data(stream_ids,packet['writer'])
    scale = net.reference(models['A'],x[:4096])
    for method in net.WRITERS:
        key = 'A'+method
        author,training[key] = train.fit(out,mode,method,models['A'],x,refs['pilot'],scale=scale)
        senders[method] = author.writer
        writer_report[method] = {}
        for name in groups:
            observations = train.author_diagnostics(method,author,models['A'],refs[name])
            save(key+name,observations)
            costs = listener_score.bits(dict(chosen=observations['direct_chosen'],
                                             total=observations['direct_total']))
            entry = writer_report[method][name] = dict(bits=float(costs[:,:8].mean()))
            if 'restore' in observations:
                entry['ordered'] = float((observations['restore']==packet[name][:,:15]).mean())
        immutable(models,cfg)
        print(key,'sender diagnostics',writer_report[method])
        del author
    del x
    stamps = {k:bridge.state(m) for k,m in senders.items()}
    source = train.data(stream_ids,packet['listener'])
    transmit,traces = {},{k:{} for k in groups}
    for method in net.READERS:
        sender = senders.get(method)
        factor,pilot,wire,stamp = train.prepared(method,models,sender,source,refs['pilot'])
        transmit[method] = dict(factor=factor,sha=stamp)
        key = 'B'+method
        heads,training[key] = train.fit(out,mode,method,models['B'],source,refs['pilot'],
                                        wire=wire,test_wire=pilot)
        del wire
        for name,markers in groups.items():
            y = refs[name]
            reverse = y[:,:16].clone()
            reverse[:,:13] = reverse[:,:13].flip(1)
            table = net.pack(method,models,sender,y[:,:16],factor)
            altered = net.pack(method,models,sender,reverse,factor)
            assert torch.equal(table[:,1],altered[:,1])
            trace = score.panel_scores(models['B'],heads,table,altered,y,markers)
            save(key+name,trace)
            traces[name][method] = trace
        immutable(models,cfg)
        assert all(bridge.state(senders[k])==v for k,v in stamps.items())
        del heads
    assert len(set(training['B'+k]['initial'] for k in net.READERS))==1
    assert training['BJoint']['initial']==load(out/'setup.json')['updates']['B']
    summary = {k:score.summarize(traces[k],packet[k],groups[k]) for k in groups}
    verdicts = {k:score.both(*[v[k]['decision'] for v in summary.values()]) for k in net.WRITERS}
    return dict(setup=digest(out/'setup.json'),raw=raw,transmit=transmit,training=training,
                phase_one=writer_report,summary=summary,
                decisions=verdicts,decision=verdicts['Joint'])


def main(mode,out,root):
    out.mkdir(exist_ok=True,parents=True)
    cfg,corpus,models,packet,native,peer = sources(root)
    groups = panel.groups(packet)
    packet.update(panel.schedule(corpus,packet['held'],panel.inputs(packet)))
    cfg['packet'] = store(out,'inputs',packet,mode!='preflight')[0]
    setup = out/'setup.json'
    if mode=='preflight':
        qualify(cfg,models,corpus,packet,native,peer)
        return write(setup,cfg)
    checked = load(setup)
    assert checked.pop('observations') and checked.pop('updates')
    reference = checked.pop('baseline')
    assert cfg==checked and reference==baseline(models,packet,native,peer)
    result = run(mode,out,corpus,cfg,models,packet,groups)
    if mode=='verify':
        assert result==load(out/'scores.json')
    write(out/('verified.json' if mode=='verify' else 'scores.json'),result)
    print('Paired outcomes',result['decisions'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
