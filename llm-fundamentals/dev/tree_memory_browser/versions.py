"""Inspect the same messages as read by different versions of a tree."""
from pathlib import Path
import sys
import numpy as np

from site_core import HERE,checked,experiment,layout,read,require

F257='3b37f8b44f39fb6dbdca7bf8cd12cef60cc5f3bc0d63ba89aa79bff6596d971b'
F396='4fd69201b3e249bc7c80782684fd888720c8a05d498fedc85eb699ee24438788'
F403='2d1759da8a0c42eab8db60504d809121a9d92fa22af59f93fba0308906e71a5e'
F411='0400babbae207f79c61962cbd438fbe2cc3ee12f9afad6498164200e7b9f5f0f'
N=2048


def load_arrays(source,key):
    folder,r,_=source
    with np.load(checked(folder/(key+'.npz'),r['raw'][key])) as z:
        return dict(z)


def card(a,reference,report,keys):
    original=a['ids']
    shared={}
    for k in keys:
        entries=a[k]
        require(entries.shape==original.shape and np.all(entries<10000),k)
        before=(reference[k]==original).all(1)
        good=entries==original
        now=good.all(1)
        item=report['read'][k]
        found=dict(exact=int(now.sum()),token=float(good.mean()),
                   lost=int((before&~now).sum()),repaired=int((now&~before).sum()))
        require(all(item[tag]==v for tag,v in found.items()),'Recount failed for '+k)
        rows,cols=np.nonzero(~good)
        patches=[[] for _ in range(N)]
        for i,j in zip(rows,cols,strict=True):patches[i].extend([int(j),int(entries[i,j])])
        shared[k]=dict(**found,patches=patches)
    return dict(read=shared,order=report['order'])


def collect(root,with_second):
    p,_,cfg=experiment(root,257,'corpus',F257)
    vocab=read(checked(p/'pieces.json',cfg['artifacts']['pieces.json']))
    prior=experiment(root,396,'stableforecast',F396)
    initial=load_arrays(prior,'Practice')
    ids=initial['ids']
    require(ids.shape==(N,64) and len(vocab)==10000,'Shape mismatch')
    ref=dict(old=initial['original'],new=initial['original'])
    methods={}
    for name in ['Practice','Both','Fixed']:
        a=load_arrays(prior,name)
        for k in ['ids','oldwire','original']:np.testing.assert_array_equal(a[k],initial[k])
        methods[name]=card(a,ref,prior[1]['results'][name],('old','new'))
    if with_second:
        stage=experiment(root,403,'generations',F403)
        require(stage[2]['f396']==F396,'Wrong first update')
        ref=dict(old=initial['old'],middle=initial['new'],new=initial['new'])
        pair=experiment(root,411,'pairpractice',F411)
        require(pair[2]['f403']==F403 and pair[2]['f396']==F396,'Wrong comparison')
        for name,study in [('Latest',stage),('First',stage),('Pair',pair)]:
            a=load_arrays(study,name)
            for k in ['ids','oldwire']:np.testing.assert_array_equal(a[k],initial[k])
            np.testing.assert_array_equal(a['middlewire'],initial['wire'])
            methods[name]=card(a,ref,study[1]['results'][name],('old','middle','new'))
    return dict(vocab=vocab,ids=ids.tolist(),methods=methods,second=with_second)


if __name__=='__main__':
    root,dest=map(Path,sys.argv[1:3])
    second=F403 is not None and '--first-only' not in sys.argv[3:]
    data=collect(root,second)
    page=layout('Can a new reader open old memories?','Compatibility',
                (HERE/'versions.html').read_text(),data,(HERE/'versions.js').read_text())
    dest.write_text(page)
    print('Recounted',sum(len(m['read']) for m in data['methods'].values())*N,'message decodes')
