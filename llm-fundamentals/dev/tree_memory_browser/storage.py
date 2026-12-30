"""Recount the compressed index probes and prepare paired offline comparisons."""
from pathlib import Path
import sys
import numpy as np
from site_core import HERE,checked,experiment,layout,read,require
from mixture import PINS

F408='11c17b7d9bee64ec48db2d4c508d6ce2bf5aaaeaae15e1ea8cfb2a6db5d3d93e'
F414='2d87bbe495d9790c01309b537428ac59cb588a7f0556af6903e9a8d9ba7ecd05'
ARMS={'Full':16,'Four':4,'Two':2}
eq=np.testing.assert_array_equal


def collect(root):
    orig,_,meta=experiment(root,386,*PINS[386])
    prev,payload,_=experiment(root,408,'payload',F408)
    path,report,cfg=experiment(root,414,'indexbits',F414)
    require(cfg['f386']==PINS[386][1] and cfg['f408']==F408,'Wrong control')
    corpus=root/'llm-fundamentals/exp_00257/001_corpus'
    signed=read(checked(corpus/'verified.json',meta['f257']))
    spec=read(checked(corpus/'setup.json',signed['setup']))
    vocab=[bytes.fromhex(x) for x in read(checked(corpus/'pieces.json',spec['artifacts']['pieces.json']))]
    def text(row):return b''.join(vocab[k] for k in row).decode(errors='replace')
    sources=read(checked(orig/'source.json',meta['source']))
    with np.load(checked(orig/'panel.npz',sources['panel'])) as z:
        panel=z['active'][256:]
        passages=np.vstack([panel[:,:64],z['fill'][256:]])
    with np.load(checked(prev/'payload.npz',payload['raw']['payload'])) as z:
        eq(z['Exact'],passages)
        lengths=np.diff(np.r_[z['offset'].astype('i8'),len(z['stream'])])+4
    with np.load(checked(path/'index.npz',report['raw']['index'])) as tree:
        banks=tree['banks']
        body=[int(lengths[bank].sum())+10000 for bank in banks]
        for arm,bits in ARMS.items():
            require(tree[arm].shape==(2,40958,16*bits),'Wrong bit depth')
            n=tree[arm][0].nbytes+tree['layout'][0].nbytes
            require(report['storage'][arm]==dict(index=n,payload=body,total=[x+n for x in body]),arm)
    with np.load(checked(path/'reads.npz',report['raw']['reads'])) as z:
        suffix=z['suffix'].sum(1)
        source=z['order']
        trials={k:z[k] for k in ('present','missing')}
        for group in trials.values():eq(source[group],np.arange(3840))
        rows={}
        selected=set(range(3840))
        baseline=z['FullWinner']
        for arm in ARMS:
            accepted=z[arm+'Accept']
            gains=(suffix-z[arm+'Mix'].sum(1))/32
            ids=z[arm+'IDs']
            selected.update(ids.ravel().tolist())
            row=z[arm+'Winner']
            obs=z[arm+'Observed'].sum(2)
            eq(row,ids[np.arange(7680),obs.argmin(1)])
            s=report['methods'][arm]
            require(s['changes']==(row!=baseline).sum() and s['admitted']==accepted.sum(),'Miscount')
            require(s['correct']==(row==source).sum() and s['covered']==(ids==source[:,None]).sum(),'Wrong source')
            require(s['gates']==(accepted!=z['FullAccept']).sum(),'Different admissions')
            for k,t in trials.items():
                require(abs(gains[t].mean()-s[k]['mean'])<1e-12,k)
            rows[arm]=dict(winner=row.tolist(),accepted=accepted.tolist(),ids=ids.tolist(),
                           cost=obs.round(3).tolist(),gain=gains.round(9).tolist())
    return dict(storage=report['storage'],stats=report['methods'],trials={k:t.tolist() for k,t in trials.items()},
                text={k:text(passages[k]) for k in sorted(selected)},arms=rows,
                query=[text(row[160:256]) for row in panel],future=[text(row[256:]) for row in panel])


if __name__=='__main__':
    data=collect(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(layout('Where should we save bytes?','Storage · F408 and F414',
            (HERE/'storage.html').read_text(),data,(HERE/'storage.js').read_text()))
    print('Checked all 23,040 predictions against the original banks')
