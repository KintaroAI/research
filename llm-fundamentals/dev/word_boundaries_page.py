"""F00079 viewer and post-score check of the original sides of each join."""
from base64 import b64encode
import json
from pathlib import Path

import numpy as np

import word_boundaries as run

PARTS = ('fragment','missing','double','intact')


def original_sides(plain, pair, raw, labels, edges):
    """Classify original cuts. Visible spaces alone can hide a partial word."""
    v = np.frombuffer(raw,np.uint8)
    visible = (v[edges-1]==32).astype(int)*2 + (v[edges]==32)
    mid = np.zeros(len(edges),bool)
    for j,k in enumerate(pair):
        data = np.frombuffer(b' '+plain[k]+b' ', np.uint8)
        count = np.cumsum(labels==j)[edges-1]
        mid |= (data[count]!=32)&(data[count+1]!=32)
    origin = np.where(mid,0,np.where(visible==0,1,np.where(visible==3,2,3)))
    # Cross-check against independent slices of the two original documents.
    cursor = {k:0 for k in pair}
    left = 0
    for i,right in enumerate(edges):
        k = pair[labels[left]]
        cursor[k] += right-left
        cut = any(len(plain[x][max(0,n-1):n+1])==2 and b' ' not in plain[x][max(0,n-1):n+1]
                  for x,n in cursor.items())
        adjacent = raw[right-1:right+1].count(b' ')
        assert int(origin[i]) == (0 if cut else {0:1,1:3,2:2}[adjacent])
        left = right
    return visible,origin


def prepare(folder, name, case, passages):
    pair, width, first, kind = name.split('-')
    raw, labels = run.join(passages,pair,int(width),first,kind)
    assert run.mt.digest(raw)==case['raw']
    with np.load(folder/(name+'.npz'),allow_pickle=False) as z:
        edges = z['cuts']
        np.testing.assert_array_equal(edges,np.flatnonzero(np.diff(labels))+1)
        assert len(edges)==case['switches']
        idx = edges[:,None]-8+np.arange(8)
        total = z['Carry']-z['Age']
        early = np.stack([z[k][idx] for k in ('Carry','Age','short')],axis=2)
        delta = early[:,:,0]-early[:,:,1]
        np.testing.assert_array_equal(delta,total[idx])
    assert abs(delta.mean()-case['groups']['first8']['carry'])<1e-11
    visible, origin = original_sides(passages,pair,raw,labels,edges)
    def summarize(ids, titles):
        rows = {}
        for i,k in enumerate(titles):
            take = ids==i
            amt = float(delta[take].sum())
            rows[k] = dict(n=int(take.sum()), first8=float(delta[take].mean()) if take.any() else None,
                           contribution=amt/delta.size, share=amt/float(delta.sum()),
                           overall=amt/float(total.sum()))
        assert abs(sum(r['contribution'] for r in rows.values())-delta.mean())<1e-11
        return rows
    breakdown = dict(visible=summarize(visible,run.SEAMS),origin=summarize(origin,PARTS))
    if kind=='Words':
        assert np.all(origin==3) and np.all(visible==2)
    for k,r in case['joins'].items():
        assert r['count']==breakdown['visible'][k]['n']
        assert abs(r['contribution']-breakdown['visible'][k]['contribution'])<1e-11
    snippets = ''.join(raw[j-8:j+8].decode() for j in edges)
    assert len(snippets)==16*len(edges)
    packed = b64encode(np.ascontiguousarray(early,dtype='<f8').tobytes()).decode()
    return breakdown,dict(edges=edges.tolist(),near=snippets,visible=visible.tolist(),
                          origin=origin.tolist(),values=packed)


def render(folder):
    assert (folder/'audit.json').is_file()
    report = json.loads((folder/'summary.json').read_text())
    _, probes, _ = run.mt.corpora()
    materials = run.slices(probes)
    groups, examples = {}, {}
    for name,case in report['cases'].items():
        if case['kind'] in run.KINDS:
            groups[name],examples[name] = prepare(folder,name,case,materials)
    additional = folder/'join-types.json'
    payload = run.f77.f76.data_json(groups)
    run.f77.f76.save(additional,payload,additional.exists())
    data = dict(report=report,groups=groups,examples=examples)
    content = json.dumps(data,allow_nan=False,separators=(',',':'))
    template = Path(__file__).with_name('word_boundaries.html.in').read_text()
    assert '</' not in content and template.count('/*DATA*/')==1
    (folder/'comparison.html').write_text(template.replace('/*DATA*/',content))
