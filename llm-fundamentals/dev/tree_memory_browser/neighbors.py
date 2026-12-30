"""Render F331 word and passage neighborhoods from the same packed addresses as the study."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from site_core import checked,experiment,layout,HERE,require,read

GROUPS=['Wild animals','Fruit','Plants','Body parts','Containers','Water','Royalty','Toys']
WORDS=('lion monkey tiger elephant apple pear banana peach tree leaf flower bush hand foot arm leg '
       'box bag jar basket river pond lake ocean king queen prince princess doll kite ball puzzle').split()
PINS={328:'f10ae44694412cf0efba0ba56e3ca483a6e5a0ed8a15a102bfc7992ca8975564',
      331:'8c08dacc728382a8ff045e06090d9b7e7e5707801dce9b17b104d0f8f74547e7'}


def unit(x):
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    require((n>0).all(),'Zero representation')
    return x/n


def top(row,good,options,k):
    order=options[np.argsort(-row[options],kind='stable')]
    cut=row[order[k-1]]
    ties=np.abs(row[order]-cut)<=1e-9
    direct=row[order]>cut+1e-9
    fraction=(k-direct.sum())/ties.sum()
    score=(good[order]*(direct+fraction*ties)).sum()/k
    return order[:k].tolist(),float(score),int(max(0,direct.sum()+ties.sum()-k))


def keys(m,book):
    bit=lambda a,w:np.unpackbits(m[a],axis=1,bitorder='little').reshape(1536,-1,w)@(1<<np.arange(w))
    ids=bit('Adjacent',9)
    require(np.all(np.diff(ids,axis=1)>0),'Noncanonical set')
    x=np.zeros((1536,512))
    np.put_along_axis(x,ids,1.,axis=1)
    y=unit(book[np.arange(32),bit('Fit',12)].astype('f8').reshape(1536,512))
    return ids.reshape(2,768,-1),dict(Adjacent=x.reshape(2,768,-1),Fit=y.reshape(2,768,-1))


def build(root):
    a,_,ca=experiment(root,328,'fresh',PINS[328])
    b,r,cb=experiment(root,331,'neighborhood',PINS[331])
    require(cb['f328']==PINS[328],'Gallery mismatch')
    panel=dict(np.load(checked(a/'panel.npz',ca['panel'])))
    table=root/'llm-fundamentals/exp_00286/001_keyrate'
    ref=read(checked(table/'verified.json',cb['f286']))
    name='Synopsis-Fit384-dict.f16'
    book=np.fromfile(checked(table/name,ref['raw'][name]),dtype='<f2').reshape(32,4096,16)
    tr=dict(np.load(checked(b/'traces.npz',r['traces'])))
    codes,x=keys(np.load(checked(b/'messages.npz',r['messages'])),book)
    position=(panel['pos'].ravel()==11).astype(int)
    word=panel['word'].ravel()+np.arange(768)%8*4
    rows=[]
    for s,k,p in zip(panel['text'].flat,word,position,strict=True):
        prefix,sep,suffix=s.partition(' '+WORDS[k])
        require(bool(sep),'Marker missing')
        rows.append([int(k),int(p),prefix+' ',suffix])
    results={}
    for label,feat in x.items():
        sim=feat@feat.swapaxes(1,2)
        cats=np.arange(32)
        avg=tr[label+'Means']
        for k in range(32):
            for pos in range(2):
                idx=(word==k)&(position==pos)
                require(idx.sum()==12,'Wrong group')
                np.testing.assert_allclose(avg[:,pos,k],feat[:,idx].mean(1),atol=1e-12)
        links=unit(avg)@unit(avg[:,::-1]).swapaxes(-1,-2)
        stories=[]
        for edit in range(2):
            data=[]
            for i in range(768):
                allow=np.where((word!=word[i])&(position!=position[i]))[0]
                require(len(allow)==372,'Expected 372 choices')
                best,precision,extra=top(sim[edit,i],word//4==word[i]//4,allow,10)
                require(abs(precision-tr[label][edit,1,i])<1e-10,'Passage rank mismatch')
                data.append([best,[round(float(v),6) for v in sim[edit,i,best]],precision,extra])
            stories.append(data)
            avg_p=[top(links[edit,p,k],cats//4==k//4,cats[cats!=k],3)[1]
                   for p in range(2) for k in range(32)]
            require(abs(np.mean(avg_p)-r['aggregates'][label]['precision'][edit])<1e-10,
                    'Mean rank mismatch')
        results[label]=dict(links=links.tolist(),stories=stories,
                            pooled=[r['views'][label][x]['precision'] for x in ('intact','neutral')],
                            combined=r['aggregates'][label]['precision'])
    return dict(rows=rows,groups=GROUPS,words=WORDS,codes=codes.tolist(),methods=results)


def main():
    cli=ArgumentParser()
    cli.add_argument('root',type=Path)
    cli.add_argument('page',type=Path)
    args=cli.parse_args()
    guide=layout('Which words stay together?', 'F331 · Word neighborhoods',
                 (HERE/'neighbors.html').read_text(),build(args.root),(HERE/'neighbors.js').read_text())
    args.page.write_text(guide)


if __name__=='__main__':main()
