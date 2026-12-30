"""F271. Frozen extrapolation of F265 retrieval keys to novel actors and word orders."""
from pathlib import Path
import sys

import numpy as np
import torch

import subword_events_run as probe
import subword_consequence as fitted
import subword_return as old
import subword_role_panel as task
from subword_role_panel import HERE, SPEC, ARMS
from subword_slots import panel
from subword_common import bind, digest, load, observations, write


def bindings(f257,f259,f265,cache):
    info = bind(f257,SPEC,['subword_slots','subword_codec','subword_events','subword_events_run',
                           'subword_prior','audit259','audit260','audit261','subword_return',
                           'subword_consequence','subword_role_panel','subword_roles',
                           'test_subword_roles','audit271'])
    assert '3090' in info['device']
    for tag,src in (('f259',f259),('f265',f265)):
        score = load(src/'verified.json')
        prior = load(src/'setup.json')
        assert score == load(src/'scores.json') and score['setup']==digest(src/'setup.json')
        assert prior['f257']==info['f257']
        assert all(sha==digest(HERE/(key+'.py')) for key,sha in prior['code'].items())
        info[tag] = digest(src/'verified.json')
    assert prior['f259']==info['f259'] and score['decision']=='success'
    assert score['training']['steps']==2000
    info['weights'] = dict(Vector=digest(f259/'Vector.pt'))
    assert info['weights']['Vector']==prior['weights']==load(f259/'verified.json')['updates']['Vector']['weights']
    assert digest(f265/'frozen.npz')==prior['frozen']
    for key in old.ARMS:
        info['weights'][key] = digest(f265/(key+'.pt'))
        assert info['weights'][key]==score['training']['weights'][key]
        assert digest(f265/(key+'.npz'))==score['raw'][key]
    panels,info['data'] = task.build(f257,cache)
    return info,panels


def models(f259,f265):
    frozen = probe.frozen(f259,'Vector').requires_grad_(False)
    assert fitted.frozen_hash(frozen)==load(f265/'setup.json')['frozen_state']
    maps = {}
    for name in old.ARMS:
        m = fitted.Projector()
        m.load_state_dict(torch.load(f265/(name+'.pt'),map_location='cpu',weights_only=True))
        maps[name] = m.eval().requires_grad_(False).cuda()
    return frozen,maps


def states(frozen,maps):
    return {k:fitted.frozen_hash(model) for k,model in dict(Vector=frozen,**maps).items()}


def replay265(frozen,maps,f265,text):
    """Fixed, previously published 256-row positive control. No new query is ranked here."""
    with np.load(f265/'frozen.npz') as z:
        archive = z['report_Source'][:256]
        reference = z['report_Source_read'][:32]
        np.testing.assert_array_equal(z['text'],text)
    np.testing.assert_array_equal(probe.send(frozen,reference),archive)
    result = {}
    for name,m in maps.items():
        keys = fitted.key_wire(m,archive)
        basis = fitted.key_wire(m,text)
        with np.load(f265/(name+'.npz')) as z:
            np.testing.assert_array_equal(z['keys'][:256],keys)
            np.testing.assert_array_equal(z['text'],basis)
        _,checks = fitted.exchange(frozen,old.raw_fields(keys,basis),archive,reference)
        assert checks['addresses_changed']==checks['output_changed_on_key_swap']>0
        assert checks['queries']==checks['output_changed_on_detail_swap']
        result[name] = checks
    return result


def qualify(frozen,maps,f257,f265,panels):
    """The unmodified detail route must retain each argument, including on new wording."""
    bank = dict(text=probe.send(frozen,panel(f257,'validation')))
    info = dict(analytic=task.controls(),known=replay265(frozen,maps,f265,bank['text']),direct={})
    pieces = [bytes.fromhex(v) for v in load(f257/'pieces.json')]
    for label,p in panels.items():
        assert task.lexical(p,pieces)==info['analytic']
        a = bank[label] = probe.send(frozen,p.source)
        v,greedy = probe.read(frozen,a)
        np.testing.assert_array_equal(v,old.values(a))
        y = bank[label+'_read'] = greedy.reshape(p.source.shape)
        # Keep the generated future out of the message bank and out of ranking.
        future = p.consequence[:,0]
        _,read = probe.read(frozen,probe.send(frozen,future))
        future_hits = (read.reshape(future.shape)==future).all(-1).mean(0)
        assert min(future_hits)>=.90,(label,future_hits)
        swapped = task.direct(p.source,y[:,:,::-1],gate=False)
        assert max(map(max,swapped['actors']))<=.05,(label,swapped)
        print('Checking source',label,flush=True)
        info['direct'][label] = dict(source=task.direct(p.source,y),bad=swapped,
                                     future=future_hits.tolist(),future_sha=old.sha(read))
        bank[label+'_target_check'] = read
    return bank,info


def preflight(out,setup,bank,info):
    setup['controls'] = info
    counts = dict(source=16896, actors=132, overlap=3, positive=2, direct=16896,
                  future=2112, damage=2, analytic=4, swaps=2, wire=16896)
    setup['observations'] = observations(SPEC,{k:(0,n) for k,n in counts.items()})
    path = out/'detail.npz'
    assert not path.exists()
    np.savez(path,**bank)
    setup['detail'] = digest(path)
    write(out/'setup.json',setup)
    print('Exact source retention', {k:v['source']['exact'] for k,v in info['direct'].items()})


def retrieve(frozen,archive,text,model):
    """Key computation never sees the target, the original words or a frame label."""
    keys = fitted.key_wire(model,archive) if model is not None else archive
    calibration = fitted.key_wire(model,text) if model is not None else text
    z = task.vectors(keys,calibration)
    address,votes = task.ranking(z,z[:,:4])
    swap,other = task.ranking(z,z[:,:4,::-1])
    assert np.array_equal(votes,-other)
    assert np.array_equal(address^swap,(votes!=0).astype('i8'))
    opened = fitted.open_detail(frozen,archive,address)
    changed = fitted.open_detail(frozen,archive,swap)
    reversed_archive = archive.reshape(-1,2,1024)[:,::-1].reshape(-1,1024)
    reverse = fitted.open_detail(frozen,reversed_archive,address)
    values,guess = probe.read(frozen,keys)
    np.testing.assert_array_equal(values,old.values(keys))
    return dict(keys=keys,text=calibration,address=address,votes=votes,opened=opened,
                swapped_keys=changed,swapped_detail=reverse,forecast=guess.reshape(-1,8,2,8))


def check_and_score(p,read,item):
    pos,choices = item['address'],item['votes']
    flat = read.reshape(-1,8)
    strict = choices!=0
    np.testing.assert_array_equal(item['opened'],flat[pos])
    np.testing.assert_array_equal(item['swapped_keys'],flat[pos^strict.astype('i8')])
    np.testing.assert_array_equal(item['swapped_detail'],flat[pos^1])
    result,acc = task.measure(p,read,choices,item['opened'])
    forecast = {name:task.forecast(item['forecast'],target)
                for name,target in (('Order',p.order),('Consequence',p.consequence))}
    changes = dict(strict=int(strict.sum()),outputs_changed_by_keys=int(np.any(
        item['opened']!=item['swapped_keys'],axis=-1).sum()),outputs_changed_by_detail=int(
        np.any(item['opened']!=item['swapped_detail'],axis=-1).sum()))
    return dict(cases=result,forecast=forecast,interventions=changes,
                unique=len(np.unique(item['keys'],axis=0))),acc


def evaluate(out,frozen,maps,panels,bank,replay):
    data = dict(setup=digest(out/'setup.json'),raw={},panels={},passes={})
    matrix = {}
    for label,p in panels.items():
        arms,acc = {},{}
        for arm in ARMS:
            path = out/f'{label}_{arm}.npz'
            item = retrieve(frozen,bank[label],bank['text'],maps.get(arm))
            if replay:
                compare(path,item)
            else:
                assert not path.exists()
                np.savez(path,**item)
            data['raw'][path.name] = digest(path)
            arms[arm],acc[arm] = check_and_score(p,bank[label+'_read'],item)
        matrix[label] = acc
        paired = task.compare(p,acc['Consequence'],acc['Order'])
        data['panels'][label] = dict(arms=arms,paired=paired)
        data['passes'][label] = {k:task.decide(arms['Consequence']['cases'][k],paired[k]['opposite'])
                                 for k in task.CASES}
        for k in task.CASES:
            print(label,k, {a:[arms[a]['cases'][k][s]['half_credit']['estimate']
                               for s in task.ORDERS] for a in ARMS})
    data['name_shift'] = task.name_shift(panels['Familiar'],matrix['Familiar'],matrix['New'])
    data['decision'] = 'success' if all(all(v.values()) for v in data['passes'].values()) else 'negative'
    return data


def compare(path,reconstructed):
    with np.load(path) as original:
        assert set(original)==set(reconstructed)
        for key,x in reconstructed.items():
            assert x.dtype==original[key].dtype
            np.testing.assert_array_equal(x,original[key])


def main(mode,out,f257,f259,f265,cache):
    torch.set_float32_matmul_precision('highest')
    setup,panels = bindings(f257,f259,f265,cache)
    frozen,maps = models(f259,f265)
    setup['states'] = states(frozen,maps)
    out.mkdir(parents=True,exist_ok=True)
    if mode=='preflight':
        bank,info = qualify(frozen,maps,f257,f265,panels)
        assert setup['states']==states(frozen,maps)
        return preflight(out,setup,bank,info)
    assert mode in ('run','verify')
    prior = load(out/'setup.json')
    assert all(prior[k]==v for k,v in setup.items())
    assert prior['detail']==digest(out/'detail.npz')
    replay = mode=='verify'
    if replay:
        bank,info = qualify(frozen,maps,f257,f265,panels)
        compare(out/'detail.npz',bank)
        assert info==prior['controls']
    else:
        with np.load(out/'detail.npz') as z:
            bank = dict(z)
    result = evaluate(out,frozen,maps,panels,bank,replay)
    assert setup['states']==states(frozen,maps)
    if replay:
        assert result==load(out/'scores.json')
        write(out/'agreement.json',dict(panels=2,arms=3,errors=0))
        write(out/'verified.json',result)
    else:
        write(out/'scores.json',result)
    print(result['decision'],result['passes'])


if __name__=='__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))
