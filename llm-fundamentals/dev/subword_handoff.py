"""F285. No fitting. Search controlled transfers and decode the selected detail packets."""
from pathlib import Path
import sys

import numpy as np
import tokenizers
import torch

from adapt_writer import Writer
from bridge_probe import spread,vectors
import handoff_panel as cases
import handoff_search as search
import subword_open as reader
from subword_common import HERE,bind,digest,load,observations,write
from subword_consequence import Projector,key_wire

SPEC = HERE.parent/'tasks/00273-subword-handoff.json'
MODULES = ['subword_codec','subword_tree','subword_dense','subword_precision','subword_recursion',
           'subword_open','subword_consequence','adapt_writer','bridge_probe','audit259',
           'handoff_panel','handoff_search','subword_handoff','test_subword_handoff','audit285']


def inputs(f257,f258,f263,f276,f281,f283,f284):
    meta = bind(f257,SPEC,MODULES)
    assert '4090' in meta['device'] and reader.BATCH==32
    meta['tokenizers'] = tokenizers.__version__
    files = [(258,f258),(263,f263),(276,f276),(281,f281),(283,f283),(284,f284)]
    for n,path in files:
        rec,conf = load(path/'verified.json'),load(path/'setup.json')
        assert rec==load(path/'scores.json') and conf['f257']==meta['f257']
        assert (rec['training'] if n==258 else rec)['setup']==digest(path/'setup.json')
        for key in ('f258','f263','f276','f281','f283'):
            if key in conf:
                assert meta[key]==conf[key]
        for k,v in conf['code'].items():
            if k in MODULES:
                assert meta['code'][k]==v
        if n==258:
            assert digest(path/'terminal.pt')==rec['training']['weights']
        elif n==263:
            assert digest(path/'Mean.pt')==rec['updates']['Mean']['weights']
        elif n==281:
            assert rec['raw']==digest(path/'pairs.npz') and rec['decision']=='success'
        else:
            names = ('Dense','Mean') if n==276 else search.ARMS
            for arm in names:
                key = arm+'-val'
                assert digest(path/(key+'.npz'))==rec['raw'][key]
                if n==284:
                    assert digest(path/(arm+'.pt'))==rec['training'][arm]['weights']
            if n==283:
                assert digest(path/'maps-8192.pt')==rec['training']['weights']['8192']
        meta[f'f{n}'] = digest(path/'verified.json')
    panel,pieces = cases.generate(f257)
    parser = cases.Parser(pieces)
    parser.check(panel)
    meta['overlap'] = cases.overlap(f257,f281,panel,pieces)
    return meta,panel,pieces,parser


def models(f258,f263,f283,f284):
    dense = reader.reader('Dense',f258,None,None)
    original = reader.reader('Mean',None,f263,None)
    maps = torch.load(f283/'maps-8192.pt',map_location='cpu',weights_only=True)
    assert set(maps)==set(search.ARMS)
    fixed,live = {},{}
    for name in search.ARMS:
        fixed[name] = Projector().cuda()
        fixed[name].load_state_dict(maps[name])
        live[name] = Writer(f263).cuda()
        state = torch.load(f284/(name+'.pt'),map_location='cpu',weights_only=True)
        live[name].load_state_dict(state)
    for obj in (dense,original,*fixed.values(),*live.values()):
        obj.eval().requires_grad_(False)
    return dense,original,fixed,live


def calibration(f257,f276,f283,f284,dense,original,fixed,live):
    out = {}
    def compare(path,fresh):
        with np.load(path) as stored:
            for k,v in fresh.items():
                np.testing.assert_array_equal(v,stored[k])
    for name,model in [('Dense',dense),('Mean',original)]:
        record = reader.calibration(name,model,f257)
        compare(f276/(name+'-val.npz'),record)
        key = 'F258' if name=='Dense' else 'F263'
        out[key] = {'cal'+s:record[s+('h' if name=='Dense' else 'wire')] for s in 'qp'}
    for arm in search.ARMS:
        old = {s+'wire':key_wire(fixed[arm],out['F263']['cal'+s]) for s in 'qp'}
        compare(f283/(arm+'-val.npz'),old)
        out['F283'+arm] = {'cal'+s:old[s+'wire'] for s in 'qp'}
        rec = reader.calibration('Mean',live[arm].tree,f257)
        root = {s+'root':rec[s+'wire'] for s in 'qp'}
        head = {s+'wire':key_wire(live[arm].key,root[s+'root']) for s in 'qp'}
        compare(f284/(arm+'-val.npz'),dict(**root,**head,qp=rec['qp'],pp=rec['pp']))
        out['Root'+arm] = {'cal'+s:root[s+'root'] for s in 'qp'}
        out['F284'+arm] = {'cal'+s:head[s+'wire'] for s in 'qp'}
    assert set(out)==set(search.READERS)
    return out


def admission(meta,panel,lex,dense,original,fixed,live):
    search.analytic(panel,search.controls(panel,lex,'qp'))
    for s,depth in [('q',1),('p',3)]:
        source = panel[s][:256].copy()
        mixed = source.copy()
        mixed[1:] = 0
        for a,b in zip(reader.language(dense,source),reader.language(dense,mixed),strict=True):
            np.testing.assert_array_equal(a[0],b[0])
        for name,model in [('F263',original),*((k,m.tree) for k,m in live.items())]:
            rows = source.copy()
            sent = reader.send(model,rows,16)[0]
            changed = reader.send(model,mixed,16)[0]
            np.testing.assert_array_equal(sent[0],changed[0])
            maps = list(fixed.values()) if name=='F263' else [live[name].key]
            for head in maps:
                np.testing.assert_array_equal(key_wire(head,sent)[0],key_wire(head,changed)[0])
            ids = reader.receive(model,sent,16,depth)[1]
            wire = sent.copy()
            rows.fill(0)
            sent.fill(0)
            np.testing.assert_array_equal(reader.receive(model,wire,16,depth)[1],ids)
            np.testing.assert_array_equal(reader.receive(model,wire[::-1].copy(),16,depth)[1],ids[::-1])
    counts = dict(sources=6,panel=1536,overlap=3072,oracle=1536,damage=3,order=4,
                  archive=11,isolation=8,arguments=4)
    meta['observations'] = observations(SPEC,{k:(0,n) for k,n in counts.items()})


def capture(panel,cal,dense,original,fixed,live):
    """Inputs to this function are unique text arrays. No label or permutation enters."""
    assert set(panel)==set(cases.SIZES)
    bank = {name:dict(v) for name,v in cal.items()}
    detail = {k:{} for k in ('F263',*search.ARMS)}
    for s,ids in panel.items():
        bank['F258'][s] = reader.language(dense,ids)[1]
        depth = 3 if s=='p' else 1
        def write_read(model,name):
            wire = reader.send(model,ids,16)[0]
            detail[name][s] = reader.receive(model,wire,16,depth)[1]
            return wire
        raw = bank['F263'][s] = write_read(original,'F263')
        for a in search.ARMS:
            bank['F283'+a][s] = key_wire(fixed[a],raw)
            root = bank['Root'+a][s] = write_read(live[a].tree,a)
            bank['F284'+a][s] = key_wire(live[a].key,root)
    return bank,detail


def evaluate(panel,parser,lex,bank,detail,save):
    quality,available,geometry,features = {},{},{},{}
    for name,read in detail.items():
        save('read-'+name,read)
        quality[name],available[name] = search.decoded(panel,read,parser)
    for name,packets in bank.items():
        save('keys-'+name,packets)
        features[name] = {s:x.astype('f8') if name=='F258' else vectors(x) for s,x in packets.items()}
        geometry[name] = {s:spread(features[name][s]) for s in cases.SIZES}
    views,deltas,uncentered = {},{},{}
    for tag,fields in cases.PANELS.items():
        choices = search.controls(panel,lex,fields)
        records = views[tag] = {}
        plain = uncentered[tag] = {}
        eligibility = search.objectives(panel,fields,available)
        for name,x in features.items():
            choices[name] = search.matrix(panel,x,fields)
            raw = search.aligned(panel,search.matrix(panel,x,fields,False))
            plain[name] = {k:float(search.votes(raw,k)[0][...,0].mean()) for k in search.DIMS}
        rows,arrays = {},{}
        for name,m in choices.items():
            records[name],rows[name],raw = search.measure(panel,m,name,eligibility)
            arrays.update({name+'_'+k:v for k,v in raw.items()})
        save('scores-'+tag,arrays)
        deltas[tag] = search.effects(rows)
        print(tag,{k:[round(records[k][x]['estimate'],4) for x in search.DIMS]
                   for k in ('Trigram',*search.READERS)},flush=True)
    return dict(views=views,paired=deltas,uncentered=uncentered,detail=quality,spread=geometry,
                **search.decision(views['main'],deltas['main'],geometry))


def main(mode,out,f257,f258,f263,f276,f281,f283,f284):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    meta,panel,pieces,parser = inputs(f257,f258,f263,f276,f281,f283,f284)
    loaded = models(f258,f263,f283,f284)
    cal = calibration(f257,f276,f283,f284,*loaded)
    lex = search.lexical_rows(panel,pieces,parser)
    if mode=='preflight':
        out.mkdir(parents=True,exist_ok=True)
        admission(meta,panel,lex,*loaded)
        print('informative event overlap',meta['overlap'])
        return write(out/'setup.json',meta)
    setup = load(out/'setup.json')
    assert setup.pop('observations') and setup==meta
    raw = {}
    def save(name,data):
        raw[name] = reader.store(out,name,data,mode=='verify')
    save('panel',panel)
    bank,detail = capture({s:panel[s] for s in cases.SIZES},cal,*loaded)
    scores = evaluate(panel,parser,lex,bank,detail,save)
    result = dict(setup=digest(out/'setup.json'),raw=raw,overlap=meta['overlap'],**scores)
    print(result['decision'],flush=True)
    if mode=='run':
        write(out/'scores.json',result)
    else:
        assert result==load(out/'scores.json')
        write(out/'verified.json',result)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==10
    main(sys.argv[1],*map(Path,sys.argv[2:]))
