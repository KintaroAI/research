"""F484. Independently recount packed levels, membership and all width decisions on CPU."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from tokenizers import Tokenizer

import audit469 as base
from audit418 import arrays,check_intervals,digest,load,same
from audit453 import ORDER,verdict
from audit463 import pairs,read14,verify_huffman
from recall_panel import BLANK
from subword_recheck import corpus_matches
import suffix_panel as stories

eq = np.testing.assert_array_equal
WIDTHS = ('Q8','Q6','Q4','Q3','Q2','Q1')
CONTROLS = ('','Latest','Broken')


def inputs(root,out,cache,cfg):
    s = load(out/'source.json')
    assert cfg['fresh']==digest(out/'source.json') and s['packet']==digest(out/'selection.npz')
    assert digest(cache/'manifest.json')==s['cache']
    corpus = root/'exp_00257/001_corpus'
    train = np.memmap(corpus/'train.bin',mode='r',dtype='<u2')
    freq = np.asarray(load(corpus/'verified.json')['splits']['train']['frequencies'])
    pieces = [bytes.fromhex(p) for p in load(corpus/'pieces.json')]
    source = s['sources']
    assert set(source)==set(load(cache/'manifest.json')['shards'])|{'data40.json','data42.json','data43.json','data44.json'}
    assert 'data01.json' not in source
    text = stories.read(('data40.json',source['data40.json']))
    raw = arrays(out/'selection.npz')
    docs = {stories.canonical(text[j]) for j,_ in raw['reserve']}
    assert len(docs)==len(raw['reserve'])==9216
    with ProcessPoolExecutor(max_workers=4) as pool:
        for known in pool.map(stories.canonicalized,[(k,h) for k,h in source.items() if k!='data40.json']):
            assert docs.isdisjoint(known)
    vocab = Tokenizer.from_file(str(corpus/'tokenizer.json'))
    rows = []
    for idx,start in raw['reserve']:
        x = vocab.encode(text[idx],add_special_tokens=False).ids
        assert 0<start<len(x)-214
        r = x[start:start+214]
        assert not BLANK.search(b''.join(pieces[v] for v in r))
        rows.append(r)
    rows = np.asarray(rows,dtype='<u2')
    assert len(set(map(bytes,rows[:,:192])))==len(set(map(bytes,rows[:,-24:])))==9216
    request = dict(child=rows[:,:192].reshape(-1,48).copy(),end=rows[:,-24:].copy())
    hits = corpus_matches(train,request,freq)
    valid = np.column_stack((hits['child'].reshape(-1,4),hits['end']))
    eq(valid,raw['hits'])
    eq(rows[~valid.any(1)][:8192],raw['novel'])
    a = root/'exp_00469/001_bitmerge'
    b = root/'exp_00477/001_edgewidth'
    for ref,k in ((a,'f469'),(b,'f477')):
        assert digest(ref/'verified.json')==cfg[k] and load(ref/'verified.json')==load(ref/'scores.json')
        assert digest(ref/'setup.json')==load(ref/'verified.json')['setup']
    assert load(a/'source.json')['packet']==digest(a/'selection.npz')
    for label,value in cfg['checkpoints'].items():
        old = a if label=='Direct' else b
        info = load(old/'verified.json')['training'][label]
        assert value==info['final'] and info['weights']==digest(old/(label+'.pt'))
    orig = arrays(a/'selection.npz')
    book = np.fromfile(root/'exp_00463/001_envelope/lengths.bin',dtype='u1')
    return dict(base=orig['base'],other=orig['other'],novel=raw['novel']),pieces,freq,book


def childbits(data,source,b):
    values = np.unpackbits(data,axis=1).reshape(len(source),56,b)
    signs = values[:,:,0]
    eq(signs,source>=0)
    # Reconstruct unsigned magnitude by left shift in big-endian field order.
    level = np.zeros_like(signs,dtype='i4')
    for bit in range(1,b):
        level = 2*level+values[:,:,bit]
    eq(level,np.clip(np.floor(np.abs(source)*(2**(b-1))),0,2**(b-1)-1))


def storage(out,s,name,rows,book):
    n = len(rows)
    roots,levels = {},{}
    for k,m in s['files'].items():
        if not k.startswith(name):
            continue
        tag = k[len(name):]
        f = out/(k+'.bin')
        assert digest(f)==m['sha'] and f.stat().st_size==m['size']==m['stride']*n
        data = np.fromfile(f,dtype='u1').reshape(n,-1)
        if tag.endswith('Children'):
            child = tag[:-8]
            if child.startswith('Soft28'):
                assert m['stride']==112
                x = np.fromfile(f,dtype='>f2').astype('f4').reshape(n,56)
                assert np.isfinite(x).all() and np.abs(x).max()<=1
                levels[child] = x
            elif child=='Bit112':
                assert m['stride']==28
            else:
                assert m['stride']==7*m['bits']
                levels[child] = data
        elif tag.startswith('Raw'):
            target = rows[:,206-m['positions']:206].copy()
            if tag=='RawSwap2':
                target[:,:48] = np.roll(target[:,:48],n//2,axis=0)
            eq(read14(np.unpackbits(data,axis=1),target.shape[1]),target)
        elif tag=='Huffman':
            assert m['stride']==28
            same(verify_huffman(np.unpackbits(data,axis=1),rows[:,144:206],book),m['positions'])
        else:
            assert m['stride']==28
            bits = np.unpackbits(data,axis=1)
            eq(read14(bits[:,28:],14),rows[:,192:206])
            roots[tag] = bits[:,:28]
            assert m['distinct']==len(set(map(bytes,roots[tag])))
    for c in CONTROLS:
        original = 'Soft28'+c
        eq(roots['Signs'+c],roots[original+'Signs'])
        eq(levels['Signs'+c],levels['Q1'+c])
        for k in (*WIDTHS,'Signs'):
            code = k+c
            width = 1 if k=='Signs' else int(k[-1])
            assert levels[code].shape==(n,7*width)
            childbits(levels[code],levels[original],width)
            same((roots[code]!=roots[original]).sum(1).mean(),s['changes'][name][code])


def verify(cost,tags,report,control):
    n = len(cost['Raw16'])//2
    old,new = tags['old'],tags['new']
    assert old.sum()==control['old']>=200 and new.sum()==control['new']
    assert set(report['costs'])==set(cost)
    for k,p in cost.items():
        summary = report['costs'][k]
        same(p.mean(),summary['bits'])
        same(p[:,0].mean(),summary['first'])
        same(p[old].mean(),summary['old'])
        same(p[new].mean(),summary['new'])
    delta = cost['Raw62']-cost['Raw110']
    probes = {('Raw','full'):pairs(delta),('Raw','old'):pairs(delta,old),
              ('Raw','swap'):pairs(cost['RawSwap2']-cost['Raw110'],old)}
    gains = {}
    for key in ('Direct','Soft28',*WIDTHS,'Signs'):
        reference = key in ('Direct','Soft28')
        terms = probes if reference else gains
        v = cost[key]
        compare = [('raw','Raw16'),('latest',key+'Latest'),('broken',key+'Broken'),
                   ('original','Original'),('displaced',key+'Swap'),('huffman','Huffman'),('binary','Bit112')]
        if not reference:
            compare.extend([('full_latest','Soft28Latest'),('full_broken','Soft28Broken'),
                            ('direct','Direct'),('soft','Soft28')])
            terms[key,'old_full'] = pairs(cost['Soft28Latest']-v,old)
            terms[key,'new_full'] = pairs(cost['Soft28Latest']-v,new)
        for label,ref in compare:
            terms[key,label] = pairs(cost[ref]-v)
        terms[key,'old_latest'] = pairs(cost[key+'Latest']-v,old)
        terms[key,'old_swap'] = pairs(cost[key+'Swap']-v,old)
        terms[key,'new_latest'] = pairs(cost[key+'Latest']-v,new)
    for result,tests in ((control['stats'],probes),(report['effects'],gains)):
        assert set(tests)=={(k,j) for k,item in result.items() for j in item}
        check_intervals(result,tests,n,4694)
    requirements = [('raw',.02),('latest',.01),('broken',.01),('original',.01),
                    ('displaced',.01),('old_latest',.1),('old_swap',.1)]
    assert verdict(control['stats']['Raw'],[('full',.02),('old',.2),('swap',.2)])=='success'
    for k in ('Soft28','Direct'):
        assert verdict(control['stats'][k],requirements)=='success'
    requirements += [('full_latest',.01),('full_broken',.01),('old_full',.1),('soft',-.005),('direct',-.01)]
    for k in (*WIDTHS,'Signs'):
        tests = report['effects'][k]
        result = verdict(tests,requirements)
        if tests['direct']['mean']<=-.01 or tests['soft']['mean']<=-.005:
            result = 'negative'
        assert report['passes'][k]==result
    assert report['equal']==verdict(report['effects']['Q4'],[('binary',.005)])


def main(out,root,cache):
    cfg,s = load(out/'setup.json'),load(out/'verified.json')
    assert cfg['spec_sha256']==digest(Path(__file__).parents[1]/'tasks/00472-subword-edgepack.json')
    assert s==load(out/'scores.json') and digest(out/'setup.json')==s['setup']
    panels,pieces,freq,book = inputs(root,out,cache,cfg)
    print('Panel eligibility, F257 hits and frozen weights verified')
    for name,rows in panels.items():
        storage(out,s,name,rows,book)
        cost = {}
        for label,sha in s['raw'].items():
            if label.startswith(name):
                p = out/(label+'.npz')
                assert digest(p)==sha
                cost[label[len(name):]] = base.predictions(arrays(p),rows[:,206:])
        verify(cost,base.masks(rows,pieces,freq)['2'],s['reports'][name],cfg['controls'][name])
        print(name,'packed coordinates, root fields, forecasts, intervals and decisions verified')
    results = list(s['reports'].values())
    assert s['equal']==min((x['equal'] for x in results),key=ORDER.index)
    expected = {k:min((x['passes'][k] for x in results),key=ORDER.index) for k in (*WIDTHS,'Signs')}
    assert expected==s['passes']
    assert s['decision']==min((expected[k] for k in WIDTHS[:3]),key=ORDER.index)
    count = next((j for j,k in enumerate(WIDTHS) if expected[k]!='success'),6)
    assert s['shortest']==(None,8,6,4,3,2,1)[count]
    print('Primary',s['decision'],'shortest',s['shortest'],'equal storage',s['equal'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
