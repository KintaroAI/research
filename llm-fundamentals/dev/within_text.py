"""F00083. Change the preceding text while matching every incoming visit."""
import argparse
import json
from pathlib import Path

import numpy as np

import word_boundaries as wb

f77 = wb.f77
mt = wb.mt
ORIGINAL = '2b69fb5b7be1bcb46d73d718751545081a872e06f7df586653c60032cd9abbe3'
HALF = 32768
MATCHES = ('SS','GG','HH','SG','GS','SH','HS')
SOURCES = 'SGH'
TESTS = ((32,'all',.02),(32,'first8',.05),(256,'first8',.05))


def split(text):
    """Use the nearest word end even for the Fixed condition's midpoint."""
    return int(wb.cuts(text,HALF,True)[1])


def identity(k,offset):
    return SOURCES.index(k)*wb.LENGTH+offset


def visits(texts,pair,width,first,kind):
    """Pair order always specifies the sources of half 0 then half 1."""
    lanes = []
    for lane,k in enumerate(pair):
        whole = texts[k]
        middle = split(whole)
        start,end = (0,middle) if lane==0 else (middle,len(whole))
        edges = wb.cuts(whole[start:end],width,kind=='Words',HALF)+start
        lanes.append([(int(a),int(b)) for a,b in zip(edges[:-1],edges[1:],strict=True)])
    chunks,ids,mid = [],[],[]
    last = False
    for i in range(HALF//width):
        for lane in (first,1-first):
            k = pair[lane]
            a,b = lanes[lane][i]
            doc = texts[k]
            if chunks:
                mid.append(last or (a>0 and doc[a-1]!=32 and doc[a]!=32))
            last = b<len(doc) and doc[b-1]!=32 and doc[b]!=32
            chunks.append(doc[a:b])
            ids.append(np.arange(identity(k,a),identity(k,b),dtype=np.int32))
    raw = b''.join(chunks)
    positions = np.concatenate(ids)
    cuts = np.cumsum(list(map(len,chunks)))[:-1]
    assert len(cuts)==len(mid)==2*HALF//width-1
    assert len(positions)==len(raw)==len(np.unique(positions))
    for j,k in enumerate(pair):
        h = split(texts[k])
        expect = texts[k][h:] if j else texts[k][:h]
        assert b''.join(chunks[j^first::2])==expect
    if kind=='Words':
        assert not any(mid) and all(v[0]!=32 and v[-1]==32 for v in chunks)
    return raw,positions,cuts,np.array(mid,bool)


def groups(n,cuts):
    first = cuts-8
    early = (first[:,None]+np.arange(8)).ravel()
    later = np.zeros(n,bool)
    later[first[0]:] = True
    later[early] = False
    return dict(all=np.arange(n),first8=early,later=np.flatnonzero(later),
                first=first,second=first+1)


def scores(costs,short,index):
    values = {k:float(v[index].mean()) for k,v in costs.items()}
    assert len(index)>0
    return dict(n=len(index),scores=values,carry=values['Carry']-values['Age'],
                equal=values['Equal']-values['Age'],short=float(short[index].mean()))


def split_summary(n,saved,early):
    gain = early['carry']*early['n']
    return dict(joins=n,bits=saved,mean=saved/(n*8) if n else None,
                contribution=saved/early['n'],share=saved/gain if gain>0 else None)


def measure(raw,positions,edges,mid,costs,short):
    lengths = np.diff(np.r_[0,edges,len(raw)])
    assert lengths.min()>=8
    n = len(raw)-8
    indices = groups(n,edges)
    assert len(indices['first8'])+len(indices['later'])+edges[0]-8==n
    detail = {k:scores(costs,short,i) for k,i in indices.items()}
    early = indices['first8'].reshape(-1,8)
    gain = costs['Carry']-costs['Age']
    source = {k:positions[i+8] for k,i in indices.items()}
    result = dict(raw=mt.digest(raw),rows=n,joins=len(edges),rate=len(edges)*1000/n,
                  shortest=int(lengths.min()),longest=int(lengths.max()),groups=detail,
                  split=split_summary(int(mid.sum()),float(gain[early[mid]].sum()),detail['first8']))
    return result,source


def pool(a,b):
    combined = {}
    for name,x in a['groups'].items():
        y = b['groups'][name]
        n = x['n']+y['n']
        def mean(p,q):
            return (p*x['n']+q*y['n'])/n
        z = {k:mean(v,y['scores'][k]) for k,v in x['scores'].items()}
        combined[name] = dict(n=n,scores=z,carry=z['Carry']-z['Age'],equal=z['Equal']-z['Age'],
                              short=mean(x['short'],y['short']))
    rows = combined['all']['n']
    joins = a['joins']+b['joins']
    v,w = a['split'],b['split']
    return dict(rows=rows,joins=joins,rate=1000*joins/rows,groups=combined,
                shortest=min(a['shortest'],b['shortest']),longest=max(a['longest'],b['longest']),
                split=split_summary(v['joins']+w['joins'],v['bits']+w['bits'],combined['first8']))


def control(cases,positions,pair):
    """Within and Across must forecast exactly the same target identities by group."""
    k = pair[1]
    pairs = {'Within':('SS',k+k),'Across':(pair,pair[::-1])}
    combined = {name:pool(cases[x],cases[y]) for name,(x,y) in pairs.items()}
    checks = {}
    for group in combined['Within']['groups']:
        vectors = [np.sort(np.r_[positions[x][group],positions[y][group]])
                   for x,y in pairs.values()]
        np.testing.assert_array_equal(*vectors)
        v = vectors[0]
        assert np.all(v[1:]>v[:-1])
        checks[group] = dict(n=len(v),digest=mt.digest(v.astype('<i4').tobytes()))
    return dict(**combined,identities=checks)


def decisions(table):
    """Input keys are (width, starting half, cut rule), each with group savings."""
    thresholds,ratios = [],[]
    for width,group,minimum in TESTS:
        for first in (0,1):
            fixed,words = (table[width,first,k][group] for k in wb.KINDS)
            ratio = words/fixed if fixed>0 else None
            thresholds.append(dict(width=width,first=first,group=group,fixed=fixed,words=words,
                                   minimum=minimum,delta=words-fixed,retained=ratio))
            ratios.append(ratio)
    benefit = all(row['fixed']>=row['minimum'] for row in thresholds)
    sensitive = None if None in ratios else max(ratios)<.5
    return dict(benefit=benefit,sensitive=sensitive,passed=benefit and sensitive is True,
                checks=thresholds)


def verdicts(cases,pools):
    results = {}
    def unpack(label):
        table = {}
        for w in (32,256):
            for first in (0,1):
                for kind in wb.KINDS:
                    stem = f'{w}-{first}-{kind}'
                    if len(label)==1:
                        v = cases[label+label+'-'+stem]
                    else:
                        pair,condition = label.split('-')
                        v = pools[pair+'-'+stem][condition]
                    table[w,first,kind] = {k:r['carry'] for k,r in v['groups'].items()}
        return decisions(table)
    for source in SOURCES:
        results[source] = unpack(source)
    for pair in ('SG','SH'):
        x,y = [unpack(pair+'-'+condition) for condition in ('Within','Across')]
        similar = [a['fixed']/b['fixed'] if b['fixed']>0 else None
                   for a,b in zip(x['checks'],y['checks'],strict=True)]
        matched = x['passed'] and y['passed']
        results[pair] = dict(Within=x,Across=y,matched=matched,relative=similar,
            comparable=matched and min(similar)>=.5,
            consistent=matched and all(results[k]['passed'] for k in pair))
    return results


def predict(raw,trees):
    x = f77.f76.st.samples(raw)
    emissions = np.stack([f77.probabilities(trees[k],x) for k in f77.TREES],1)
    costs,pref,states,posterior = f77.evaluate(emissions,256)
    costs['Equal'] = f77.passages.filter25.mix_loss(-np.log2(emissions[:,:,8]),.5)
    short = states[:,:,:8].sum((1,2))
    assert all(np.isfinite(z).all() for z in [*costs.values(),pref,states,posterior])
    return emissions,costs,pref,states,posterior,short


def execute(args):
    verify = args.action=='verify'
    if not verify:
        args.out.mkdir(parents=True,exist_ok=True)
        if any(args.out.iterdir()):
            raise FileExistsError('Choose an empty directory')
    old = (args.original/'summary.json').read_bytes()
    assert mt.digest(old)==ORIGINAL
    original = json.loads(old)
    assert original['code']==mt.digest(Path(wb.__file__).read_bytes())
    _,probes,trees,memory = f77.inputs(args.base)
    assert original['base']==f77.BASE and original['memory']==memory and original['rate']==256
    texts = wb.slices(probes)
    halves = {k:[split(x),len(x)-split(x)] for k,x in texts.items()}
    print('Half lengths',halves,flush=True)
    cases,pools = {},{}
    if verify:
        from check_within_text import Reader
        reader = Reader(probes,trees)

    def evaluate(name,raw,positions,cuts,mid):
        emissions,costs,pref,states,post,short = predict(raw,trees)
        if name.startswith('Solo'):
            case = dict(raw=mt.digest(raw),rows=len(raw)-8,groups=dict(
                all=scores(costs,short,np.arange(len(raw)-8))))
            identities = {}
        else:
            case,identities = measure(raw,positions,cuts,mid,costs,short)
        case['hashes'] = {k:mt.digest(z.tobytes()) for k,z in
                          dict(costs,states=states,pref=pref,posterior=post).items()}
        trace = dict(costs,cuts=cuts,short=short,split=mid)
        if name.startswith('Solo'):
            before = original['cases'][name]
            for k in ('raw','rows','hashes'):
                assert case[k]==before[k]
            assert case['groups']['all']==before['groups']['all']
            with np.load(args.original/(name+'.npz'),allow_pickle=False) as ref:
                for k in ref.files:
                    np.testing.assert_array_equal(trace[k],ref[k])
        path = args.out/(name+'.npz')
        if verify:
            with np.load(path,allow_pickle=False) as ref:
                assert set(ref.files)==set(trace)
                for k in trace:
                    np.testing.assert_array_equal(trace[k],ref[k])
            reader.check(name,case,raw,positions,trace,emissions,pref,states,post)
        else:
            np.savez_compressed(path,**trace)
        cases[name] = case
        g = case['groups']
        print(name,'vs Carry',g['all']['carry'],'first8',g.get('first8',{}).get('carry'),flush=True)
        return identities

    for k,x in texts.items():
        evaluate('Solo-'+k,x,None,np.empty(0,np.int64),np.empty(0,bool))
    for width in (32,256):
        for first in (0,1):
            for kind in wb.KINDS:
                stem = f'{width}-{first}-{kind}'
                ids,rows = {},{}
                for pair in MATCHES:
                    name = pair+'-'+stem
                    ids[pair] = evaluate(name,*visits(texts,pair,width,first,kind))
                    rows[pair] = cases[name]
                for pair in ('SG','SH'):
                    pools[pair+'-'+stem] = control(rows,ids,pair)
                if verify:
                    reader.match(stem,pools)
    verdict = verdicts(cases,pools)
    data = dict(code=mt.digest(Path(__file__).read_bytes()),base=f77.BASE,original=ORIGINAL,
                rate=256,memory=memory,halves=halves,cases=cases,pools=pools,verdicts=verdict)
    f77.f76.save(args.out/'summary.json',f77.f76.data_json(data),verify)
    if verify:
        reader.finish(args.out,data)
    for label,v in verdict.items():
        print(label,{k:value for k,value in v.items() if not isinstance(value,(list,dict))})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['run','verify','page'])
    for key in ('out','base','original'):
        parser.add_argument('--'+key,type=Path,required=True)
    args = parser.parse_args()
    if args.action=='page':
        from within_text_page import render
        render(args.out)
    else:
        execute(args)
