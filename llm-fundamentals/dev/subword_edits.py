"""F288. Frozen readers receive edited eight-ID packets with no text or side information."""
from pathlib import Path
import sys

import numpy as np
import tokenizers
import torch

import edit_panel as panel
import edit_scores as stats
import subword_events_run as continuous
import subword_rate as grouped
from subword_codec import Codec
from subword_common import HERE,bind,digest,load,observations,write
from subword_tree import Tree
from subword_model import FIRST

SPEC = HERE.parent/'tasks/00276-subword-edits.json'
MODULES = ['subword_codec','subword_tree','subword_events','subword_events_run','subword_slots',
           'subword_bits','subword_rate','edit_panel','edit_scores','subword_edits','audit288',
           'test_subword_edits']


def inputs(f257,f259,f263,f264):
    meta = bind(f257,SPEC,MODULES)
    assert '3090' in meta['device'] and grouped.BATCH==continuous.BATCH==256
    meta['tokenizers'] = tokenizers.__version__
    for n,path in [(259,f259),(263,f263),(264,f264)]:
        info,setup = load(path/'verified.json'),load(path/'setup.json')
        assert setup['f257']==meta['f257']
        assert info['setup']==digest(path/'setup.json') and info==load(path/'scores.json')
        if n==263:
            assert setup['f259']==meta['f259']
        for k,h in setup['code'].items():
            if k in meta['code']:
                assert h==meta['code'][k]
        for name in (('G4',) if n==264 else ('Mean','Vector')):
            rec = info['updates'][name]
            assert digest(path/(name+'.pt'))==rec['weights']
            assert digest(path/(name+'.npz'))==rec['raw']
        meta['f'+str(n)] = digest(path/'verified.json')
    ref,test = panel.panel(f257)
    meta['overlap'] = panel.overlap(f257,ref,test)
    return meta,ref,test


def load_reader(name,f259,f263,f264):
    if name=='G4':
        codec,base,stem = grouped.Grouped(4),f264,'G4'
    elif name.startswith('F263'):
        codec,base,stem = Tree(name[4:]),f263,name[4:]
    else:
        codec,base,stem = Codec(name[4:]),f259,name[4:]
    codec.load_state_dict(torch.load(base/(stem+'.pt'),map_location='cpu',weights_only=True))
    codec.requires_grad_(False).eval()
    table = None
    if name=='G4':
        raw = codec.base.table.weight[FIRST:].numpy().astype('f8').reshape(4096,4,64)
        table = panel.unit(raw)
    return codec.cuda(),table,base/(stem+'.npz')


def send(model,ids,table):
    f = continuous if table is None else grouped
    return f.send(model,ids.astype('i8'))


def read(model,wire,table):
    f = continuous if table is None else grouped
    values,pred = f.read(model,wire)[:2]
    np.testing.assert_allclose(values,panel.values(wire,table),atol=2e-7 if table is not None else 0,rtol=0)
    assert pred.shape==(len(wire),8) and pred.max()<10000 and pred.min()>=0
    return pred.astype('<u2')


def archive(model,table,path):
    with np.load(path) as saved:
        tree = 'wire0' in saved.files
        ids = saved['ids'].reshape(-1,8)[:256].copy()
        wire = saved['wire0' if tree else 'wire'][:256]
        prior = (saved['pred'][0,0] if tree else saved['pred'][0]).reshape(-1,8)[:256]
    actual = send(model,ids,table)
    pred = read(model,actual,table)
    np.testing.assert_array_equal(send(model,ids,table),actual)
    np.testing.assert_array_equal(read(model,actual,table),pred)
    acc = float((pred==ids).mean())
    match = float((prior==pred).mean())
    assert acc>=(.85 if table is not None else .95)
    assert match>=(.98 if table is not None else .99)
    return dict(accuracy=acc,agreement=match,packet_diffs=int((actual!=wire).any(1).sum()),
                choice_diffs=int((prior!=pred).sum()))


def checked_reader(model,table,rows):
    x = rows.copy()
    wire = send(model,x,table)
    assert wire.shape==(len(x),12 if table is not None else 1024)
    before = read(model,wire,table)
    x.fill(0)
    np.testing.assert_array_equal(read(model,wire[::-1].copy(),table),before[::-1])
    x[::2] = rows[::2]
    np.testing.assert_array_equal(send(model,x,table)[::2],wire[::2])
    return wire,before


def qualification(ref,test,left,right):
    a,b = stats.baseline(ref,left),stats.baseline(test,right)
    return dict(reference=a,evaluation=b,qualified=stats.qualify(a,b))


def preflight(meta,ref,test,f259,f263,f264):
    stats.controls(ref,test)
    records = meta['archive'] = {}
    initial = meta['baseline'] = {}
    for name in panel.READERS:
        model,table,path = load_reader(name,f259,f263,f264)
        records[name] = archive(model,table,path)
        wire,pred = checked_reader(model,table,np.concatenate((ref,test)))
        prior,clean = np.split(wire,2)
        initial[name] = qualification(ref,test,*np.split(pred,2))
        print(name,'qualified',initial[name]['qualified'],'archive',records[name],flush=True)
        ops = panel.directions(panel.values(prior,table))
        assert np.isfinite(ops['Direct']).all() and not np.array_equal(ops['Direct'],ops['Unrelated'])
        if name=='F263Mean':
            interventions,_ = panel.edits(prior,clean,None,True)
            assert len(panel.TRACE)==9 and np.array_equal(interventions[panel.TRACE[0]],clean)
            one = panel.values(clean,None)+np.repeat(ops['Direct'].reshape(40,2,256),64,0)
            np.testing.assert_array_equal(interventions[panel.TRACE[-1]],panel.project(one,None))
            for k in panel.TRACE:
                assert np.isfinite(panel.values(interventions[k],None)).all()
        if table is not None:
            ids = (np.arange(4096)[:,None,None]+np.arange(8).reshape(1,2,4)*163)%4096
            packets = panel.pack(ids)
            np.testing.assert_array_equal(packets,grouped.serialize(ids))
            np.testing.assert_array_equal(panel.unpack(packets),ids)
            np.testing.assert_array_equal(panel.project(panel.values(packets,table),table),packets)
            np.testing.assert_array_equal(panel.project(panel.values(wire,table),table),wire)
    n = dict(sources=3,strings=5120,readers=5,identity=4,erasure=5,direction=20,
             dictionary=4096,wire=5,trace=9)
    meta['observations'] = observations(SPEC,{k:(0,v) for k,v in n.items()})


def execute(out,name,model,table,ref,test,setup,verify):
    archive_path = out/(name+'.npz')
    source = send(model,np.concatenate((ref,test)),table)
    prior,clean = np.split(source,2)
    if verify:
        saved = np.load(archive_path)
        np.testing.assert_array_equal(source,saved['source'])
        prior,clean = np.split(saved['source'],2)
    wires,ops = panel.edits(prior,clean,table,name=='F263Mean')
    # Target is a control only. It is assembled after generating all edited messages.
    wires['Target'] = clean[panel.REVERSE]
    expect = list(panel.METHODS)+([*panel.TRACE[1:-1]] if name=='F263Mean' else [])
    assert set(expect)==set(wires)
    records = dict(source=source,delta=ops['Direct'],other=ops['Unrelated'])
    if table is not None:
        records['dictionary'] = table
    for policy in expect:
        records[policy+'_wire'] = wires[policy]
    if verify:
        for k,v in records.items():
            np.testing.assert_array_equal(v,saved[k])
        wires = {k:saved[k+'_wire'] for k in expect}
    # Only packet bytes reach the reader. The model has no state carried between rows.
    base = records['reference'] = read(model,prior,table)
    predictions = {}
    for policy in expect:
        predictions[policy] = records[policy] = read(model,wires[policy],table)
    np.testing.assert_array_equal(predictions['Plain'][panel.REVERSE],predictions['Target'])
    assert setup['baseline'][name]==qualification(ref,test,base,predictions['Plain'])
    result = stats.report(ref,test,base,predictions,wires)
    result['alignment'] = panel.alignment(prior,clean,table)
    if verify:
        assert set(records)==set(saved)
        for key,array in records.items():
            np.testing.assert_array_equal(array,saved[key])
        saved.close()
    else:
        with archive_path.open('xb') as file:
            np.savez(file,**records)
    return result,digest(archive_path)


def main(mode,out,f257,f259,f263,f264):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    meta,ref,test = inputs(f257,f259,f263,f264)
    if mode=='preflight':
        out.mkdir(parents=True,exist_ok=True)
        preflight(meta,ref,test,f259,f263,f264)
        return write(out/'setup.json',meta)
    setup = load(out/'setup.json')
    assert setup['observations'] and {k:v for k,v in setup.items() if k not in
           ('baseline','archive','observations')}==meta
    verify = mode=='verify'
    if verify:
        with np.load(out/'panel.npz') as data:
            for k,v in [('ref',ref),('test',test),('labels',panel.IX)]:
                np.testing.assert_array_equal(v,data[k])
    else:
        with (out/'panel.npz').open('xb') as file:
            np.savez(file,ref=ref,test=test,labels=panel.IX)
    arms,raw = {},{'panel':digest(out/'panel.npz')}
    for n in panel.READERS:
        model,table,path = load_reader(n,f259,f263,f264)
        assert archive(model,table,path)==setup['archive'][n]
        arms[n],raw[n] = execute(out,n,model,table,ref,test,setup,verify)
        print(n,{k:round(v['exact']['estimate'],4) for k,v in arms[n]['scores'].items()},flush=True)
    primary = arms['F263Mean']
    decision = ('inconclusive' if not primary['qualified'] else
                'success' if primary['direct_pass'] else 'negative')
    record = dict(setup=digest(out/'setup.json'),raw=raw,arms=arms,decision=decision,
                  analogy=primary['analogy_pass'],overlap=meta['overlap'])
    if verify:
        assert record==load(out/'scores.json')
        write(out/'verified.json',record)
    else:
        write(out/'scores.json',record)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==7
    main(sys.argv[1],*map(Path,sys.argv[2:]))
