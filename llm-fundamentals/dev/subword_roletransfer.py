"""F302. Do two F296 copying interventions retain the arguments and expose the roles?"""
from pathlib import Path
import sys

import numpy as np
import tokenizers
import torch

import handoff_panel as cases
import roleprobe_panel as folds
import roleprobe_score as ridge
import roletransfer_score as score
import subword_open as reader
from subword_common import HERE,bind,digest,load,observations,write
from subword_roleprobe import MODULES
from subword_tree import Tree
import unfold_role as unfold

SPEC = HERE.parent/'tasks/00290-subword-roletransfer.json'
CODE = [*MODULES,'unfold_role','subword_unfold','audit300','test_subword_unfold',
        'roletransfer_score','subword_roletransfer','audit302','test_subword_roletransfer']
ARCHIVES = {285:('panel','keys-F263','read-F263'),297:('fit','keys-F263','scores-F263'),
            300:('wire','margins','votes')}


def read(path):
    with np.load(path,allow_pickle=False) as data:
        return dict(data)


def inputs(f257,f263,f285,f296,f297,f300):
    cfg = bind(f257,SPEC,CODE)
    assert '4090' in cfg['device'] and reader.BATCH==32
    cfg['tokenizers'] = tokenizers.__version__
    records,settings = {},{}
    for n,path in ((263,f263),(285,f285),(296,f296),(297,f297),(300,f300)):
        r = records[n] = load(path/'verified.json')
        assert r==load(path/'scores.json') and r['setup']==digest(path/'setup.json')
        setup = settings[n] = load(path/'setup.json')
        assert setup['device']==cfg['device']
        for k in ('f257','f263','f285','f297'):
            if k in setup:
                assert setup[k]==cfg[k]
        for name,value in setup['code'].items():
            if name in cfg['code']:
                assert cfg['code'][name]==value
        for name in ARCHIVES.get(n,()):
            assert digest(path/(name+'.npz'))==r['raw'][name]
        cfg['f'+str(n)] = digest(path/'verified.json')
    assert settings[263]['f259']==settings[296]['f259']
    assert settings[263]['starts']==settings[296]['starts']
    for n,parents in [(285,(263,)),(296,(263,)),(297,(263,285)),(300,(263,285,297))]:
        for parent in (257,*parents):
            assert settings[n][f'f{parent}']==cfg[f'f{parent}']
    files = dict(Reference=f263/'Mean.pt',Uniform=f296/'Uniform.pt',Freeze=f296/'Freeze.pt')
    updates = dict(Reference=records[263]['updates']['Mean'],**records[296]['updates'])
    assert set(updates)==set(files)==set(score.ARMS)
    cfg['steps'],cfg['weights'] = {},{}
    for name,path in files.items():
        trial = updates[name]
        assert digest(path)==trial['weights'] and trial['steps'] in (10000,30000)
        cfg['steps'][name],cfg['weights'][name] = trial['steps'],trial['weights']
    assert cfg['steps']['Reference']==30000
    a,fit = read(f285/'panel.npz'),read(f297/'fit.npz')
    pieces = [bytes.fromhex(x) for x in load(f257/'pieces.json')]
    folds.check(fit,a,pieces)
    score.reversal_check(a)
    np.testing.assert_array_equal(fit['shuffles'],folds.damaged())
    parser = cases.Parser(pieces)
    markers = {}
    for key in ('F259',*score.ARMS):
        path = f296/(key+'-markers.npz')
        assert digest(path)==records[296]['markers'][key]
        with np.load(path,allow_pickle=False) as data:
            pred = data['pred']
            assert pred.shape==(10000,4,8)
            markers[key] = {name:int((pred[i]==i).sum())
                            for name,i in zip(cases.ACTORS,parser.actor,strict=True)}
    return cfg,a,fit,parser,files,markers,records


def writer(path):
    tree = Tree('Mean')
    tree.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return tree.eval().cuda().requires_grad_(False)


@torch.no_grad()
def capture(model,rows):
    """Only the three raw text arrays reach this writer. Preserve F300's batch geometry."""
    assert set(rows)==set('qpe') and reader.BATCH==32
    packets = {}
    for s in 'qpe':
        data = rows[s].copy()
        message = reader.send(model,data,16)[0]
        packets[s] = message.copy()
        if s=='p':
            # Internal 128-row child batches in a 64-ID send differ in FP16.
            packets['Stored'] = reader.send(model,data.reshape(-1,16),16)[0]
        data.fill(0)
        message.fill(0)
        children,ids = reader.receive(model,packets[s],16,3 if s=='p' else 1)
        packets['read_'+s] = ids
        if s=='p':
            packets['Expanded'] = children
            packets['Retyped'] = reader.send(model,ids.reshape(-1,16),16)[0]
    return packets


def held_identity(a,packets):
    stored = packets['Stored'].reshape(-1,4,1024)
    event = stored[np.arange(len(stored)),a['positions']]
    np.testing.assert_array_equal(event[a['pi']],packets['e'][a['ei']])
    for pos in range(4):
        background = np.delete(stored[a['positions']==pos],pos,axis=1)
        assert np.all(background==background[:1])


def donor(model,a):
    """Thirty-two simultaneous row replacements after erasing the writer input."""
    for s in 'qpe':
        rows = a[s][:32].copy()
        packet = reader.send(model,rows,16)[0].copy()
        rows.fill(0)
        depth = 3 if s=='p' else 1
        first,got = reader.receive(model,packet,16,depth)
        copied = np.roll(packet,16,axis=0)
        assert not np.array_equal(packet,copied)
        packet.fill(0)
        second,changed = reader.receive(model,copied,16,depth)
        np.testing.assert_array_equal(changed,np.roll(got,16,axis=0))
        np.testing.assert_array_equal(second.reshape(32,-1),np.roll(first.reshape(32,-1),16,axis=0))
        assert not np.array_equal(first,second)


def reference(paths,records,bank,packets,weights,gaps,votes,summary):
    f285,f297,f300 = paths
    assert score.fingerprints(weights)==records[297]['weights']['F263']['held']
    with np.load(f285/'keys-F263.npz') as test,np.load(f285/'read-F263.npz') as decoded:
        for s in 'qpe':
            np.testing.assert_array_equal(packets[s],test[s])
            np.testing.assert_array_equal(packets['read_'+s],decoded[s])
    with np.load(f297/'keys-F263.npz') as train,np.load(f297/'scores-F263.npz') as probe:
        for s in 'qpe':
            np.testing.assert_array_equal(bank[s],train[s])
        for j,k in enumerate(('Direct','Isolated','Transfer')):
            np.testing.assert_array_equal(votes[k],probe['credit'][0,j,9:18])
    with np.load(f300/'wire.npz') as wire,np.load(f300/'votes.npz') as hits,np.load(f300/'margins.npz') as old:
        for k in wire:
            np.testing.assert_array_equal(wire[k],packets[k if k!='decoded' else 'read_p'])
        for k in hits:
            np.testing.assert_array_equal(votes[k],hits[k])
        for k in old:
            np.testing.assert_allclose(gaps[k],old[k],atol=1e-10,rtol=1e-10)
    for key,cells in summary['ordinary'].items():
        assert records[300][key]==cells
    assert summary['fidelity']==records[300]['fidelity']
    for s,fields in summary['fields'].items():
        for k in ('arguments','invalid','exact','tokens','event_tokens'):
            assert fields[k]==records[285]['detail']['F263'][s][k]


def evaluate(model,a,fit,parser,legacy):
    bank = {s:reader.send(model,fit[s],16)[0] for s in 'qpe'}
    packets = capture(model,{s:a[s] for s in 'qpe'})
    held_identity(a,packets)
    weights = score.learn(fit,bank)
    gaps,votes = score.predict(a,packets,weights,weights if legacy is None else legacy)
    flags,fields = score.evaluate_fields(a,packets,parser)
    summary,rows = score.summarize(a,flags,votes)
    wire = dict(Stored=packets['Stored'],Expanded=packets['Expanded'],decoded=packets['read_p'])
    summary.update(fields=fields,weights=score.fingerprints(weights),fidelity=unfold.fidelity(a,wire))
    raw = dict(fit=bank,packets=packets,margins=gaps,votes=votes,fields=flags)
    return raw,summary,rows,weights


def preflight(out,cfg,a,fit,parser,files,records,paths):
    from test_subword_roletransfer import controls
    out.mkdir(exist_ok=True,parents=True)
    controls()
    ridge.controls(fit,a)
    for side in 'qpe':
        true = cases.event(a,side,a[side])
        clean = score.field_rows(side,true,true,parser)
        assert clean[:,0].all() and clean[:,2:].all() and not clean[:,1].any()
        i = 1 if side=='q' else 4
        for cols in ([i,i+6],[i+1],[i+4],[i+5]):
            bad = true.copy()
            if len(cols)==2:
                bad[:,cols] = true[:,cols[::-1]]
            else:
                bad[:,cols] = parser.actor[0]
            fields = score.field_rows(side,true,bad,parser)
            assert not fields[:,0].any() and np.all(fields[:,2]==(cols==[i+4]))
    for name in score.ARMS:
        model = writer(files[name])
        donor(model,a)
        if name=='Reference':
            raw,summary,_,weights = evaluate(model,a,fit,parser,None)
            reference(paths,records,raw['fit'],raw['packets'],weights,raw['margins'],raw['votes'],summary)
            del raw
        del model
    counts = dict(sources=6,fit=17920,folds=8,packets=len(a['p']),donor=32,isolation=8,
                  fields=len(a['p']),assisted=len(a['cells'])*2,decision=8)
    cfg.update(observations=observations(SPEC,{k:(0,v) for k,v in counts.items()}))
    write(out/'setup.json',cfg)
    print('F285 fields, F297 weights, F300 packets, donor, assignment and gate checks passed.')


def main(mode,out,f257,f263,f285,f296,f297,f300):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    cfg,a,fit,parser,files,markers,records = inputs(f257,f263,f285,f296,f297,f300)
    paths = f285,f297,f300
    if mode=='preflight':
        return preflight(out,cfg,a,fit,parser,files,records,paths)
    prior = load(out/'setup.json')
    assert prior.pop('observations') and prior==cfg
    verify = mode=='verify'
    arms,raw,paired,judgments = {},{},{},{}
    legacy,base = None,None
    for name in score.ARMS:
        model = writer(files[name])
        payload,summary,rows,weights = evaluate(model,a,fit,parser,legacy)
        del model
        arms[name] = summary
        if name=='Reference':
            reference(paths,records,payload['fit'],payload['packets'],weights,
                      payload['margins'],payload['votes'],summary)
            legacy,base = weights,rows
        else:
            delta = paired[name] = score.compare(a,base,rows)
            judgments[name] = score.decision(cfg['steps'][name],delta,summary['ordinary']['scores']['Expanded'])
        for suffix,data in payload.items():
            key = name+'-'+suffix
            raw[key] = reader.store(out,key,data,verify)
        print(name,'arguments',summary['arguments']['estimate'],
              'expanded',summary['ordinary']['scores']['Expanded']['estimate'],
              'assisted',summary['assisted']['Expanded']['estimate'],judgments.get(name),flush=True)
        del payload
    r = dict(setup=digest(out/'setup.json'),steps=cfg['steps'],arms=arms,markers=markers,paired=paired,
             judgments=judgments,decision=judgments['Uniform']['decision'],raw=raw)
    if verify:
        assert r==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),r)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==9
    main(sys.argv[1],*map(Path,sys.argv[2:]))
