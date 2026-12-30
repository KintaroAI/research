"""Show each merge and the underlying word similarities from F350, F351 and F353."""
from pathlib import Path
import sys
import numpy as np
from site_core import experiment,checked,require,HERE,layout

PINS={353:'a25845d33365d111e848be8ea4cdac9679c012f0da39d1eeac85748d0e375b9f',
      350:'d324b686dcd429ab12897e219130fb02f382bab4507ebe1fb17fdd496e3c4d55',
      351:'15da5a6ff0fc0bb9d45d7a8f1e058d90f179d5b6cca4d2b5fef7bff310456ba6'}
LABELS=['Transport','Clothing','Instruments','Furniture','Food','Weather','Relatives','Tableware']


def unpack(folder,study,key):
    k,s=key.split('-',1)
    v=study['views'][k][s]
    a=np.load(checked(folder/(key+'.npz'),study['raw'][key]))
    order,tree,sim=a['order'],a['tree'],a['data']@a['data'].T
    nodes=[[int(i)] for i in order]
    purity=[]
    merges=[]
    for i,j in tree:
        x,y=nodes[i],nodes[j]
        row=x+y
        cats=[w//4%8 for w in row]
        for left in x:
            for right in y:
                label=left//4%8
                if label==right//4%8:purity.append(cats.count(label)/len(row))
        merges.append([int(i),int(j),round(float(sim[np.ix_(x,y)].mean()),6)])
        nodes.append(row)
    require(len(purity)==224 and len(set(nodes[-1]))==64,'Hierarchy mismatch')
    require(abs(np.mean(purity)-v['purity'])<1e-9,'Purity mismatch')
    votes=[]
    for i in range(64):
        options=np.arange(32)+32*(i<32)
        best=options[sim[i,options].max()-sim[i,options]<=1e-9]
        votes.append(best.tolist())
    rate=np.mean([np.mean([i//4%8==j//4%8 for j in a]) for i,a in enumerate(votes)])
    require(abs(rate-v['hit'])<1e-9,'Other-bank score mismatch')
    return dict(order=order.tolist(),merges=merges,votes=votes,purity=v['purity'],
                hit=v['hit'],null=v['null_mean'],q99=v['q99'])


def build(root):
    models={}
    terms=None
    for n,name in ((350,'grouping'),(351,'origin'),(353,'placement')):
        folder,r,c=experiment(root,n,name,PINS[n])
        require(terms is None or terms==c['terms'],'Word families differ')
        terms=c['terms']
        for key in r['raw']:
            if n==353 and '-' not in key:continue
            require(key not in models,'Duplicate view')
            models[key]=unpack(folder,r,key)
    return dict(models=models,terms=terms,categories=LABELS)


if __name__=='__main__':
    page=layout('Which words belong together?','F350, F351 and F353 · Categories',
        (HERE/'clusters.html').read_text(),build(Path(sys.argv[1])),(HERE/'clusters.js').read_text())
    Path(sys.argv[2]).write_text(page,encoding='utf-8')
