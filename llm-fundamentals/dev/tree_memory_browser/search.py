"""Create the F339 budget explorer, recomputing all 46,080 top-ten overlaps."""
from pathlib import Path
import sys
import numpy as np
from site_core import read,layout,checked,experiment,HERE,require

PIN='f64cf7e1b671ae1a421ef63e719c18d33202971825762243a4d937e94aa639f1'
WIDTHS=[1,4,8,16,32,64]


def rank(value,cut):
    # Give every tied item a fractional vote, including when it is the sole hit.
    x=np.asarray(value,dtype='f8')
    require(np.isfinite(x).all() and x.ndim==2 and len(x)==len(cut),'Invalid scores')
    other=np.abs(x-cut[:,0:1])<=1e-9
    full=(x>cut[:,0:1]+1e-9)+other*cut[:,1:]
    m=min(10,x.shape[1])
    threshold=np.sort(x,axis=-1)[:,[-m]]
    direct=x>threshold+1e-9
    tied=np.abs(x-threshold)<=1e-9
    votes=direct+tied*((m-direct.sum(1))/tied.sum(1))[:,None]
    credit=np.minimum(votes,full)
    return credit.sum(1)/10,credit


def build(root):
    path,s,c=experiment(root,339,'indexscale',PIN)
    p,_,gallery=experiment(root,328,'fresh',c['f328'])
    source,data,meta=experiment(root,257,'corpus',c['f257'])
    pieces=[bytes.fromhex(t) for t in read(checked(source/'pieces.json',meta['artifacts']['pieces.json']))]
    corpus=np.memmap(checked(source/'report.bin',data['splits']['report']['sha']),mode='r',dtype='<u2')
    corpus=corpus[:98304*16].reshape(-1,16)
    q=np.load(checked(p/'panel.npz',gallery['panel']))['ids'].reshape(768,16)
    def text(x):return b''.join(pieces[t] for t in x).decode('utf-8',errors='replace')
    examples=[text(x) for x in q[:8]]
    records={}
    labels={}
    for size,row in s['views'].items():
        records[size]={}
        n=int(size)
        for method in ('Grouped','Order'):
            key=method+size
            bundle=np.load(checked(path/(key+'.npz'),s['raw'][key]))
            for width in WIDTHS:
                w=str(width)
                ref=row[method][w]
                x=bundle['scores'+w]
                idx=bundle['leaves'+w]
                count=bundle['visits'+w].shape[1]
                require(x.shape==idx.shape==(768,3*width),'Wrong number of passages read')
                require(count==sum(min(1<<j,2*width) for j in range(1,(n//3).bit_length())),'Visit count')
                require(row[method]['bytes']==52*n+1024*(2*(n//3)-2),'Index cost')
                hits,credit=rank(x,bundle['cut'])
                np.testing.assert_allclose(hits.reshape(-1,16).mean(1),ref['episodes'],atol=1e-10)
                choices=[]
                for i in range(len(examples)):
                    found=[]
                    for j in np.argsort(-x[i],kind='stable')[:10]:
                        k=int(idx[i,j])
                        labels[k]=text(corpus[k])
                        found.append([k,round(x[i,j],6),round(credit[i,j],4)])
                    choices.append(dict(recall=hits[i],found=found))
                records[size].setdefault(w,{})[method]=dict(recall=ref['estimate'],ci=ref['ci95'],
                     literal=ref['literal'],parents=count,leaves=x.shape[1],storage=row[method]['bytes'],cases=choices)
    return dict(views=records,examples=examples,passages=labels,widths=WIDTHS)


if __name__=='__main__':
    target=Path(sys.argv[2])
    data=build(Path(sys.argv[1]))
    html=layout('How deep should we search?','F339 · Selective reads',
                (HERE/'search.html').read_text(),data,(HERE/'search.js').read_text())
    target.write_text(html,encoding='utf-8')
