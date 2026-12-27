"""F00088. Pair the archived predictions by original passage offset and render a local viewer."""
from base64 import b64encode
import json
from pathlib import Path

import numpy as np

import check_within_text as reader
import context_reset as run


def load(args,name):
    old = args.original/(name+'.npz')
    new = args.out/(name+'.npz')
    with np.load(old,allow_pickle=False) as x, np.load(new,allow_pickle=False) as y:
        np.testing.assert_array_equal(x['cuts'],y['cuts'])
        np.testing.assert_array_equal(x['short'],y['age_short'])
        values = np.stack([x['Carry'],x['Age'],y['Separate'],y['carry_tree'],y['age_tree'],
                           y['separate_tree'],x['short'],y['short']],axis=-1)
        return values,x['cuts']


def prepare(args,name,texts,probes,case):
    pair,width,first,rule = name.split('-')
    raw,positions,cuts,mid = run.f83.visits(texts,pair,int(width),int(first),rule)
    assert run.mt.digest(raw)==case['raw']
    values,edges = load(args,name)
    np.testing.assert_array_equal(cuts,edges)
    take = cuts[:,None]-8+np.arange(8)
    early = values[take]
    g = case['groups']
    diff = values[:,0:2]-values[:,2:3]
    for j,k in enumerate(('Carry','Age')):
        assert abs(diff[take,j].mean()-g['first8']['saved'][k])<1e-11
        assert abs(diff[:,j].mean()-g['all']['saved'][k])<1e-11
        assert abs(early[:,1,6+j].mean()-g['second'][('age_short','short')[j]])<1e-11
    assert len(cuts)==case['joins']
    packed = b64encode(np.ascontiguousarray(early,dtype='<f8').tobytes()).decode()
    snippets = ''.join(raw[i-8:i+8].decode() for i in cuts)
    assert len(snippets)==16*len(cuts)
    examples = dict(values=packed,split=mid.tolist(),contexts=snippets,
                    offsets=positions[cuts].tolist(),curve=early.mean(0).tolist())
    # Verify a second construction of all target identities and ages before
    # using them to match with the uninterrupted controls.
    ids,_,_,_,masks = reader.block_indices(reader.rebuild(probes,name))
    np.testing.assert_array_equal(ids,positions)
    eligible = np.zeros(len(diff),np.int8)
    eligible[masks['first8']] = 1
    eligible[masks['later']] = 2
    return examples,(ids[8:],diff,eligible)


def means(delta):
    return {k:float(v) for k,v in zip(('Carry','Age'),delta.mean(0),strict=True)}


def matched(rows,solo,pair,first):
    """Post-score diagnostic using existing forecasts only. No filter sees these tags."""
    ids,saved,group = (np.concatenate(x) for x in zip(*rows,strict=True))
    doc,pos = np.divmod(ids,65536)
    result = {}
    matched_ids,observed,uninterrupted,category = [],[],[],[]
    for k in pair:
        take = doc=='SGH'.index(k)
        result[k] = dict(n=int(take.sum()),saved=means(saved[take]))
        shared = take&(pos>=8)
        # Independently pair sorted target ids. Solo always warms up at the
        # beginning of each text, unlike a stream starting on the second half.
        src = 'SGH'.index(k)*65536+8+np.arange(len(solo[k]))
        common,left,right = np.intersect1d(ids,src,assume_unique=True,return_indices=True)
        np.testing.assert_array_equal(np.sort(ids[shared]),common)
        np.testing.assert_array_equal(pos[left]-8,right)
        actual = saved[left]
        original = solo[k][right]
        result[k].update(shared=len(common),interleaved=means(actual),solo=means(original),
                         difference=means(actual-original))
        matched_ids.append(common)
        observed.append(actual)
        uninterrupted.append(original)
        category.append(group[left])
    common = np.concatenate(matched_ids)
    live = np.concatenate(observed)
    base = np.concatenate(uninterrupted)
    subset = np.concatenate(category)
    assert len(ids)-len(common)==16*first and len(np.unique(common))==len(common)
    delta = live-base
    summary = dict(shared=len(common),interleaved=means(live),solo=means(base),
                   difference=means(delta),first8=means(delta[subset==1]),
                   later=means(delta[subset==2]),by_source=result)
    return summary,common


def render(args):
    report = json.loads((args.out/'summary.json').read_text())
    audit = json.loads((args.out/'audit.json').read_text())
    assert audit['decisions_identical'] and audit['matched']==160
    _,probes,_,_ = run.inputs(args)
    texts = run.f83.wb.slices(probes)
    examples,extra,solo = {},{},{}
    for k in 'SGH':
        v,_ = load(args,'Solo-'+k)
        solo[k] = v[:,0:2]-v[:,2:3]
        for label,x in means(solo[k]).items():
            assert abs(report['cases']['Solo-'+k]['groups']['all']['saved'][label]-x)<1e-11
    for w in (32,256):
        for first in (0,1):
            for rule in ('Fixed','Words'):
                stem = f'-{w}-{first}-{rule}'
                rows = {}
                for letters in run.f83.MATCHES:
                    name = letters+stem
                    examples[name],rows[letters] = prepare(args,name,texts,probes,report['cases'][name])
                for pair in ('SG','SH'):
                    a,ids = matched([rows['SS'],rows[pair[1]*2]],solo,pair,first)
                    b,other = matched([rows[pair],rows[pair[::-1]]],solo,pair,first)
                    np.testing.assert_array_equal(ids,other)
                    extra[pair+stem] = dict(Within=a,Across=b)
                    for label,z in extra[pair+stem].items():
                        block = report['pools'][pair+stem][label]
                        for ref in ('Carry','Age'):
                            total = sum(q['n']*q['saved'][ref] for q in z['by_source'].values())
                            assert abs(total/block['rows']-block['groups']['all']['saved'][ref])<1e-11
    fname = args.out/'matched-solo.json'
    run.f77.f76.save(fname,run.f77.f76.data_json(extra),fname.exists())
    payload = json.dumps(dict(report=report,examples=examples,diagnostic=extra),
                         separators=(',',':'),allow_nan=False)
    template = Path(__file__).with_name('context_reset.html.in').read_text()
    assert '</' not in payload and template.count('/*DATA*/')==1
    (args.out/'comparison.html').write_text(template.replace('/*DATA*/',payload))
    print(len(examples),'stream traces and',sum(len(q['offsets']) for q in examples.values()),'joins')
