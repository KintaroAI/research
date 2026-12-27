"""F00083. Preserve every join's two costs and short-history weight for offline inspection."""
from base64 import b64encode
import json
from pathlib import Path

import numpy as np

import within_text as run


def prepare(folder,name,texts,case):
    pair,width,first,rule = name.split('-')
    raw,positions,cuts,mid = run.visits(texts,pair,int(width),int(first),rule)
    assert run.mt.digest(raw)==case['raw']
    with np.load(folder/(name+'.npz'),allow_pickle=False) as z:
        np.testing.assert_array_equal(cuts,z['cuts'])
        np.testing.assert_array_equal(mid,z['split'])
        idx = cuts[:,None]-8+np.arange(8)
        trace = np.stack([z[k][idx] for k in ('Carry','Age','short')],axis=-1)
    delta = trace[:,:,0]-trace[:,:,1]
    assert abs(delta.mean()-case['groups']['first8']['carry'])<1e-11
    assert abs(delta[:,0].mean()-case['groups']['first']['carry'])<1e-11
    assert abs(trace[:,1,2].mean()-case['groups']['second']['short'])<1e-11
    assert abs(delta[mid].sum()-case['split']['bits'])<1e-8
    assert len(cuts)==case['joins']
    packed = b64encode(np.ascontiguousarray(trace,dtype='<f8').tobytes()).decode()
    snippets = ''.join(raw[i-8:i+8].decode() for i in cuts)
    assert len(snippets)==16*len(cuts)
    return dict(values=packed,split=mid.tolist(),contexts=snippets,
                offsets=positions[cuts].tolist(),curve=delta.mean(0).tolist())


def render(folder):
    report = json.loads((folder/'summary.json').read_text())
    audit = json.loads((folder/'audit.json').read_text())
    assert audit['decisions_identical'] and audit['exact_match_groups']==80
    _,probes,_ = run.mt.corpora()
    texts = run.wb.slices(probes)
    examples = {name:prepare(folder,name,texts,case) for name,case in report['cases'].items()
                if not name.startswith('Solo')}
    for stem in report['pools']:
        pair,width,first,rule = stem.split('-')
        for incoming in pair:
            other = pair.replace(incoming,'')
            def one(lanes):
                return examples['-'.join((lanes,width,first,rule))]
            x = one(incoming*2)
            different = [one(incoming+other),one(other+incoming)]
            for j,offset in enumerate(x['offsets']):
                lane = (int(first)+j+1)%2
                y = different[lane]
                start = 16*j+8
                assert x['contexts'][start:start+8]==y['contexts'][start:start+8]
                assert offset==y['offsets'][j]
                assert run.SOURCES[offset//65536]==incoming
    payload = json.dumps(dict(report=report,examples=examples),allow_nan=False,separators=(',',':'))
    template = Path(__file__).with_name('within_text.html.in').read_text()
    assert '</' not in payload and template.count('/*DATA*/')==1
    (folder/'comparison.html').write_text(template.replace('/*DATA*/',payload))
    print(len(examples),'streams and',sum(len(x['offsets']) for x in examples.values()),'joins')
