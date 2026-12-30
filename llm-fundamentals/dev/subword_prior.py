"""F261. Repeat the F259 codecs with only their language parameters pretrained."""
from pathlib import Path
import sys

import numpy as np
import torch

import subword_slots as slots
import subword_events as events
import subword_events_run as probe
from subword_common import (HERE, Step, bind, digest, fingerprint, load, observations,
                            stream, vector, write)
from subword_codec import ARMS, BATCH, Codec, objective
from subword_model import WORDS, FIRST


SPEC = HERE.parent/'tasks/00249-subword-prior.json'


def bindings(f257, f258, f259, f260, cache):
    setup = bind(f257,SPEC,['subword_slots','subword_codec','subword_events','subword_events_run',
                            'audit259','audit260','subword_prior','audit261','test_subword_prior'])
    old, panels = probe.bindings(f257,f259,cache)
    panel_setup = load(f260/'setup.json')
    assert all(panel_setup[k] == v for k,v in old.items())
    panel_scores = load(f260/'verified.json')
    assert panel_scores == load(f260/'scores.json')
    assert panel_scores['setup'] == digest(f260/'setup.json')
    reader = load(f258/'verified.json')
    assert reader == load(f258/'scores.json')
    assert reader['training']['setup'] == digest(f258/'setup.json')
    assert reader['training']['weights'] == digest(f258/'terminal.pt')
    assert reader['text']['bits'] < reader['text']['unigram']
    source = load(f258/'setup.json')
    assert source['f257'] == setup['f257']
    for key in ('subword_common','subword_model','subword_dense'):
        assert source['code'][key] == digest(HERE/(key+'.py'))
    assert source['spec_sha256'] == digest(HERE.parent/'tasks/00246-subword-dense.json')
    scratch = load(f259/'verified.json')
    starts, rates = slots.schedule(len(stream(f257,'train')),10000,slots.SEED)
    for name in ARMS:
        assert panel_scores['raw'][name] == digest(f260/(name+'.npz'))
        log = f259/(name+'-updates.npz')
        record = scratch['updates'][name]
        assert record['log'] == digest(log)
        with np.load(log) as data:
            n = record['steps']
            assert n in (5000,10000)
            np.testing.assert_array_equal(starts[:n],data['starts'])
            np.testing.assert_array_equal(rates[:n],data['rates'])
    setup.update(f258=digest(f258/'verified.json'),f259=old['f259'],f260=digest(f260/'verified.json'),
                 panels=old['panels'], weights=reader['training']['weights'], starts=fingerprint(starts),
                 rates=fingerprint(rates), scratch=load(f259/'setup.json')['initial'],
                 prior_seconds=reader['training']['seconds'], prior_decision=reader['decision'])
    return setup, panels, starts, rates


@torch.no_grad()
def install(model,state):
    """Only language rows, layers and final norm transfer. Never mutate the donor."""
    table = model.base.table.weight
    initial = table[WORDS:].clone()
    positions = model.positions.clone()
    assert not torch.equal(state['table.weight'][:WORDS],table[:WORDS])
    model.base.load_state_dict(state)
    table[WORDS:].copy_(initial)
    assert torch.equal(model.positions,positions) and torch.equal(table[WORDS:],initial)
    assert torch.equal(table[:WORDS],state['table.weight'][:WORDS])
    assert torch.isfinite(vector(model)).all()


def fresh(name, state, setup):
    torch.manual_seed(slots.SEED)
    model = Codec(name)
    assert fingerprint(vector(model).numpy()) == setup['scratch']
    install(model,state)
    assert fingerprint(vector(model).numpy()) == setup['initial']
    return model.cuda()


def source_info(state,setup):
    torch.manual_seed(slots.SEED)
    model = Codec('Vector')
    def scales():
        table = model.base.table.weight.detach()
        return {key:float(x.double().square().mean().sqrt()) for key,x in (
            ('words',table[:WORDS]), ('requests',table[WORDS:FIRST]),
            ('codes',table[FIRST:]), ('positions',model.positions.detach()))}
    scratch = scales()
    assert fingerprint(vector(model).numpy()) == setup['scratch']
    install(model,state)
    setup.update(initial=fingerprint(vector(model).numpy()), rms=dict(scratch=scratch, prior=scales()))
    assert setup['initial'] != setup['scratch']


def preflight(out,f257,state,setup,panels):
    setup['controls'] = {k:events.qualify(p) for k,p in panels.items()}
    val = slots.panel(f257,'validation')
    packed = val[:BATCH].astype('<u2')
    np.testing.assert_array_equal(np.frombuffer(packed.tobytes(),dtype='<u2'),val[:BATCH].ravel())
    damaged = packed.copy()
    damaged[0,0] ^= 1
    assert fingerprint(damaged) != fingerprint(packed)
    xy = torch.tensor(val[:2*BATCH],device='cuda')
    signatures = {}
    for name in ARMS:
        model = fresh(name,state,setup)
        # The graph warm-up must restore weights and leave all optimizer state zero.
        before = vector(model)
        step = Step(model,xy[:BATCH],objective)
        assert torch.equal(before,vector(model))
        assert step.opt.state and all(not t.any() for s in step.opt.state.values() for t in s.values())
        del step, model
        model = fresh(name,state,setup)
        ids = panels['pilot'].ids.copy()
        wire = probe.send(model,ids)
        evidence = probe.read(model,wire)
        ids.fill(0)
        probe.send(model,ids)
        for shift in (0,7):
            other = probe.read(model,np.roll(wire,shift,axis=0))
            for a,b in zip(evidence,other,strict=True):
                np.testing.assert_array_equal(np.roll(a,shift,axis=0),b)
        signatures[name] = slots.check_arm(model,xy)
    assert len(set(signatures.values())) == 3
    counts = dict(input=4,order=BATCH,reserve=4098,isolation=3,oracle=2,distinct=1,gradients=3,updates=6)
    setup.update(signatures=signatures,observations=observations(SPEC,{k:(0,n) for k,n in counts.items()}))
    write(out/'setup.json',setup)
    print(setup['rms'],setup['observations'])


def balance(raw):
    z = raw['vectors'].astype('f8')-raw['center']
    z = z.reshape(len(z),4,2,-1)
    q, r, d = events.Q, events.R, events.D
    margin = (events._cos(z[:,q,d],z[:,r,d])-events._cos(z[:,q,d],z[:,r,1-d]))
    credit = (events._compare(margin)+1)/2
    return np.column_stack([credit[:,use].mean(axis=1) for use in events.STRATA.values()])


def paired(panel,raw,original,exact,old_exact):
    """Resample one difference per group, clustering by the same name pair as F260."""
    change = balance(raw)-balance(original)
    rows = events._confidence(panel,change,5000,260)
    return dict(exact=exact-old_exact, **dict(zip(events.STRATA,rows,strict=True)))


def qualifies(scores,change):
    opposite = change['opposite_order']
    return bool(probe.passed(scores) and change['exact'] >= -.01 and
                opposite['estimate'] >= .05 and opposite['ci95'][0] > 0)


def execute(out,f257,f259,f260,setup,state,panel,starts,rates,replay):
    old = load(out/'scores.json') if replay else None
    scratch = load(f259/'verified.json')['arms']
    baseline = load(f260/'verified.json')['arms']
    ids = slots.panel(f257,'report')
    val = slots.panel(f257,'validation')
    if not replay:
        assert not list(out.glob('*.pt'))
        text = torch.tensor(np.asarray(stream(f257,'train')),device='cuda',dtype=torch.int32)
    arms, updates, scores, changes, files, errors = {}, {}, {}, {}, {}, {}
    for name in ARMS:
        model = fresh(name,state,setup)
        path = out/(name+'-events.npz')
        if replay:
            updates[name] = old['updates'][name]
            errors[name] = slots.replay(out,name,model,ids,updates[name])
            arms[name] = old['arms'][name]  # CPU audit independently recounts saved decodes.
            with np.load(path) as saved:
                raw = probe.collect(model,panel,val,saved)
        else:
            updates[name] = slots.train(out,name,model,text,val,starts,rates)
            arms[name] = slots.save_panel(out,name,model,ids,updates[name])
            raw = probe.collect(model,panel,val)
            assert not path.exists()
            np.savez(path,**raw)
        files[name] = digest(path)
        scores[name] = probe.score(panel,raw)
        with np.load(f260/(name+'.npz')) as previous:
            comparison = changes[name] = paired(panel,raw,previous,arms[name]['clean']['exact'],
                                                scratch[name]['clean']['exact'])
        for key in events.STRATA:
            def estimate(item):
                return item['retrieval'][key]['half_credit']['estimate']
            assert abs(comparison[key]['estimate']-estimate(scores[name])+estimate(baseline[name]))<1e-12
        print(name,arms[name]['clean'],comparison)
    passed = {k:qualifies(scores[k],changes[k]) for k in ARMS}
    result = dict(arms=arms,updates=updates,events=scores,paired=changes,raw=files,passed=passed,
                  decision='success' if passed['Vector'] else 'negative',setup=digest(out/'setup.json'))
    if replay:
        assert old == result
        write(out/'agreement.json',errors)
        write(out/'verified.json',result)
    else:
        write(out/'scores.json',result)
    print(result['decision'])


def main(mode,out,f257,f258,f259,f260,cache):
    setup,panels,starts,rates = bindings(f257,f258,f259,f260,cache)
    state = torch.load(f258/'terminal.pt',map_location='cpu',weights_only=True)
    source_info(state,setup)
    out.mkdir(exist_ok=True,parents=True)
    if mode == 'preflight':
        return preflight(out,f257,state,setup,panels)
    saved = load(out/'setup.json')
    for k in ('controls','signatures','observations'):
        assert saved.pop(k)
    assert saved == setup and mode in ('run','verify')
    execute(out,f257,f259,f260,setup,state,panels['report'],starts,rates,mode=='verify')


if __name__ == '__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))
