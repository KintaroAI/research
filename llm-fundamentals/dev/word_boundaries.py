"""F00079. Preserve the chronological characters and change only the cuts."""
import argparse
import json
from pathlib import Path

import numpy as np

import hidden_context as f77
from hidden_context import mt

ORIGINAL = '20f491d5a978c596b1bdd1c40f744438341269feca835f20f57abc9cd72aa9b7'
LENGTH = 65536
KINDS = ('Fixed','Words')
SEAMS = ('letters','letter_space','space_letter','spaces')
RATE = 256


def slices(probes):
    out = {}
    for k, drop in zip('SGH',(2,1,3),strict=True):
        x = probes[k][:LENGTH]
        stop = x.rfind(b' ')+1
        assert x[0]!=32 and stop == LENGTH-drop and b'  ' not in x
        out[k] = x[:stop]
    return out


def cuts(raw, width, words, nominal=LENGTH):
    """Partition after spaces, nearest to fixed multiples. Match earlier on a tie."""
    assert nominal % width == 0
    target = np.arange(width, nominal, width)
    if words:
        spaces = np.flatnonzero(np.frombuffer(raw, np.uint8)==32)+1
        assert len(spaces)
        at = np.searchsorted(spaces, target)
        low = spaces[np.maximum(0,at-1)]
        high = spaces[np.minimum(at,len(spaces)-1)]
        boundary = np.where(abs(target-low)<=abs(high-target),low,high)
    else:
        boundary = target
    edges = np.r_[0, boundary, len(raw)]
    assert np.diff(edges).min() >= 8
    return edges


def join(trimmed, pair, width, first, kind):
    assert pair in ('SG','SH') and first in pair and kind in KINDS
    order = pair if pair[0] == first else pair[::-1]
    edges = {k: cuts(trimmed[k], width, kind=='Words') for k in pair}
    chunks, ids = [], []
    for j in range(LENGTH//width):
        for k in order:
            a,b = edges[k][j:j+2]
            chunks.append(trimmed[k][a:b])
            ids.append(pair.index(k))
    labels = np.repeat(np.array(ids,np.uint8), list(map(len,chunks)))
    raw = b''.join(chunks)
    assert len(raw) == len(labels)
    for j,k in enumerate(pair):
        assert np.frombuffer(raw,np.uint8)[labels==j].tobytes() == trimmed[k]
    if kind == 'Words':
        assert b'  ' not in raw and all(x.endswith(b' ') and x[0]!=32 for x in chunks)
    return raw, labels


def situations(probes,trimmed):
    # Reproduce all fixed, untrimmed controls before evaluating the new cases.
    for width in (256,32):
        for first in 'SG':
            raw, labels = f77.passages.stream(probes,width,first)
            yield f'Original-{width}-{first}', 'SG',width,first,'Original',raw,labels
    for source in 'SGH':
        raw = trimmed[source]
        yield 'Solo-'+source,source,0,source,'Solo',raw,np.zeros(len(raw),np.uint8)
    for pair in ('SG','SH'):
        for width in (256,32):
            for first in pair:
                for kind in KINDS:
                    raw, labels = join(trimmed,pair,width,first,kind)
                    yield f'{pair}-{width}-{first}-{kind}',pair,width,first,kind,raw,labels


def groups(raw, labels, width, pair, kind, costs, short):
    """Evaluate positions after predictions are complete. No labels enter scoring."""
    n = len(raw)-8
    boundaries = np.flatnonzero(labels[1:]!=labels[:-1])+1
    lengths = np.diff(np.r_[0, boundaries, len(raw)])
    result = dict(raw=mt.digest(raw), rows=n, switches=len(boundaries),
                  rate=len(boundaries)*1000/n, shortest=int(lengths.min()),
                  longest=int(lengths.max()), mean=float(lengths.mean()))
    def row(index):
        count = len(index)
        assert count > 0
        scores = {k:float(v[index].mean()) for k,v in costs.items()}
        return dict(n=count, scores=scores, carry=scores['Carry']-scores['Age'],
                    equal=scores['Equal']-scores['Age'], short=float(short[index].mean()))
    all_rows = np.arange(n)
    summaries = dict(all=row(all_rows))
    for j,k in enumerate(pair):
        summaries[k] = row(np.flatnonzero(labels[8:]==j))
    result['groups'] = summaries
    if not width:
        assert not len(boundaries)
        return result, boundaries
    assert len(boundaries)==2*LENGTH//width-1 and lengths.min()>=8
    positions = np.arange(8,len(raw))
    post = positions >= boundaries[0]
    since = positions-np.maximum.accumulate(np.where(np.isin(positions,boundaries),positions,0))
    early = (boundaries[:,None]-8)+np.arange(8)
    np.testing.assert_array_equal(np.flatnonzero(post & (since<8)),early.ravel())
    summaries.update(initial=row(np.flatnonzero(~post)), first8=row(early.ravel()),
                     later=row(np.flatnonzero(post & (since>=8))))
    result['ages'] = [row(early[:,j]) for j in range(8)]
    offsets = []
    for j in (0,1):
        per = lengths[labels[np.r_[0,boundaries]]==j]
        offsets.extend(np.cumsum(per)[:-1]-np.arange(width,LENGTH,width))
    displacement = np.abs(offsets)
    result.update(moved=int((displacement>0).sum()), max_shift=int(displacement.max()),
                  mean_shift=float(displacement.mean()), cuts=len(offsets))
    assert kind == 'Words' or not any(offsets)
    values = np.frombuffer(raw,np.uint8)
    code = (values[boundaries-1]==32).astype(int)*2 + (values[boundaries]==32)
    result['joins'] = {}
    for i,key in enumerate(SEAMS):
        pick = code==i
        idx = early[pick].ravel()
        result['joins'][key] = dict(count=int(pick.sum()), group=row(idx) if len(idx) else None,
            contribution=float((costs['Carry'][idx]-costs['Age'][idx]).sum()/early.size))
    assert kind!='Words' or np.all(code==2)
    assert abs(sum(v['contribution'] for v in result['joins'].values())-summaries['first8']['carry'])<1e-10
    return result, boundaries


def classify(width,pair,case):
    g = case['groups']
    threshold = (min(g['all']['carry'],g['all']['equal'])>=.02 if width==32
                 else g['all']['carry']>=-.005)
    return dict(quality=threshold and min(g[k]['carry'] for k in pair)>=-.01,
                first8=g['first8']['carry']>=.05)


def verdict(cases,pair):
    tests = {}
    ratios = []
    quality = explanation = True
    for width in (256,32):
        for first in pair:
            name = f'{pair}-{width}-{first}'
            fixed, words = [cases[name+'-'+kind] for kind in KINDS]
            assert all(fixed[k]==words[k] for k in ('rows','switches','rate','mean'))
            d = classify(width,pair,words)
            quality &= d['quality']
            explanation &= d['first8']
            d['retained'] = {}
            for group in ('first8','all'):
                a, b = [c['groups'][group]['carry'] for c in (fixed,words)]
                d['retained'][group] = b/a if a>0 else None
                if width==32 or group=='first8':
                    ratios.append(d['retained'][group])
            tests[name] = d
    if any(x is None for x in ratios):
        sensitivity = 'inconclusive'
    elif min(ratios)>=.5:
        sensitivity = 'retained'
    elif max(ratios[-4:])<.5:
        sensitivity = 'sensitive'
    else:
        sensitivity = 'mixed'
    solo = {k:cases['Solo-'+k]['groups']['all']['carry']>=-.005 for k in pair}
    return dict(cases=tests, quality=quality, solo=solo, passed=quality and all(solo.values()),
                explanation=explanation,sensitivity=sensitivity)


def reproduce(args, ref, earlier, name, width, first, raw, labels, x, trees,
              emissions,costs,pref,states,posterior):
    """Verify the untrimmed F00077 forecasts against both parent archives."""
    key = f'{width}-{first}'
    old = earlier['cases'][key]
    assert old['raw'] == mt.digest(raw)
    complete = dict(costs,Pooled=f77.pc.predict(trees['Pooled'],x,batch=1024)[0])
    f77.compare(args.base,key,ref['cases'][key],raw,emissions,complete,pref)
    copy = f77.summarize(width,raw,labels,complete,pref,states,posterior)
    assert old['rates']['256'] == copy, name
    with np.load(args.original/(key+'.npz'),allow_pickle=False) as z:
        for label, vec in [('loss',costs['Age']),('second',states[:,1].sum(1)),
                           ('short',states[:,:,:8].sum((1,2)))]:
            np.testing.assert_array_equal(z['256-'+label],vec)


def execute(args):
    verify = args.action=='verify'
    if not verify:
        args.out.mkdir(parents=True,exist_ok=True)
        if any(args.out.iterdir()):
            raise FileExistsError('Choose an empty directory')
    previous = (args.original/'summary.json').read_bytes()
    assert mt.digest(previous)==ORIGINAL
    earlier = json.loads(previous)
    assert earlier['code'] == mt.digest(Path(f77.__file__).read_bytes())
    ref, probes, trees, memory = f77.inputs(args.base)
    assert earlier['base']==f77.BASE and memory==earlier['memory']
    common = slices(probes)
    cases = {}
    if verify:
        from check_word_boundaries import Reader
        reader = Reader(probes,trees)
    for name,pair,width,first,kind,raw,labels in situations(probes,common):
        x = f77.f76.st.samples(raw)
        emissions = np.stack([f77.probabilities(trees[k],x) for k in f77.TREES],1)
        costs, pref, states, posterior = f77.evaluate(emissions,RATE)
        costs['Equal'] = f77.passages.filter25.mix_loss(-np.log2(emissions[:,:,8]),.5)
        if kind == 'Original':
            reproduce(args,ref,earlier,name,width,first,raw,labels,x,trees,
                      emissions,costs,pref,states,posterior)
        assert all(np.isfinite(z).all() for z in [*costs.values(),pref,states,posterior])
        short = states[:,:,:8].sum((1,2))
        case, cuts = groups(raw,labels,width,pair,kind,costs,short)
        case.update(pair=pair,width=width,first=first,kind=kind,
                    hashes={k:mt.digest(z.tobytes()) for k,z in
                            dict(costs,states=states,pref=pref,posterior=posterior).items()})
        cases[name] = case
        trace = dict(costs,short=short,cuts=cuts)
        path = args.out/(name+'.npz')
        if verify:
            with np.load(path,allow_pickle=False) as saved:
                assert set(trace) == set(saved.files)
                for k,z in trace.items():
                    np.testing.assert_array_equal(saved[k],z)
            reader.check(name,case,raw,labels,trace,emissions,pref,states,posterior)
        else:
            np.savez_compressed(path,**trace)
        g = case['groups']
        print(name,'vs Carry',g['all']['carry'],'vs Equal',g['all']['equal'],
              'first8',g.get('first8',{}).get('carry'),'later',g.get('later',{}).get('carry'),flush=True)
    result = dict(code=mt.digest(Path(__file__).read_bytes()), original=ORIGINAL,
                  base=f77.BASE,rate=RATE,memory=memory,cases=cases,
                  verdicts={p:verdict(cases,p) for p in ('SG','SH')})
    f77.f76.save(args.out/'summary.json',f77.f76.data_json(result),verify)
    if verify:
        reader.finish(result,args.out)
    print(args.action,result['verdicts'],flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['run','verify','page'])
    for flag in ('out','base','original'):
        cli.add_argument('--'+flag,type=Path,required=True)
    args = cli.parse_args()
    if args.action=='page':
        from word_boundaries_page import render
        render(args.out)
    else:
        execute(args)
