"""Rebuild passage acceptance and prediction costs from two frozen studies."""
from pathlib import Path
import sys
import numpy as np
from site_core import HERE,experiment,checked,require,layout,read

F376='18d51bb2dc0fd2c12248ef41e913508128ad30ad47e125badca3229b66718d0a'
F380='571bd66fc7e9771cdf9c6592ef7688188b1f992e30b2455b9a68eebd40484aef'


def arrays(folder,r,key):
    with np.load(checked(folder/(key+'.npz'),r['raw'][key])) as z:return dict(z)


def build(root):
    p,r,c=experiment(root,376,'width',F376)
    q,s,m=experiment(root,380,'accept',F380)
    require(m['f376']==F376,'Wrong acceptance experiment')
    source=read(checked(p/'source.json',c['source']))
    tok,_,manifest=experiment(root,257,'corpus',c['f257'])
    vocab=[bytes.fromhex(k) for k in read(checked(tok/'pieces.json',manifest['artifacts']['pieces.json']))]
    def render(ids):return b''.join(vocab[k] for k in ids).decode(errors='replace')
    with np.load(checked(p/'panel.npz',source['panel'])) as z:
        text=z['active'][256:]
        records=np.vstack((text[:,:64],z['fill'][256:]))
    plan=arrays(p,r,'bank')
    queries=plan['query'].ravel()
    bank=np.arange(7680)//3840
    present=bank==queries//1920
    short=arrays(p,r,'references')['suffix'].mean(1)[queries]
    choices=arrays(q,s,'choices')
    result=dict(costs=r['costs']['index'],base=float(short.mean()),methods={})
    for method in ('Rare','W16','W64','W128','Scan'):
        a=arrays(p,r,'choice-'+method)
        b=arrays(p,r,'read-'+method)
        ids=plan['bank'][bank[:,None],a['final'].reshape(-1,4)]
        hit=(ids==queries[:,None]).any(1)
        winner=ids[np.arange(len(queries)),a['rank']]
        correct=winner==queries
        gain=short-b['priced'].mean(1)
        keep={'Guard':a['accepted']}
        if method=='W64':
            for k in s['methods']:
                mask=choices['accepted-'+k]
                if k=='Guard':np.testing.assert_array_equal(keep[k],mask)
                keep[k]=mask
        output=result['methods'][method]={}
        for rule,accept in keep.items():
            x=output[rule]={}
            for tag,ix in [('present',present),('absent',~present)]:
                yes=accept&ix
                row=x[tag]=dict(found=int(hit[ix].sum()),selected=int(correct[ix].sum()),
                        good=int(correct[yes].sum()),wrong=int((~correct[yes]).sum()),
                        opens=int(yes.sum()),saved=float(gain[yes].sum()/ix.sum()),
                        refused=int((correct&ix&~accept).sum()))
                old=r['methods'][method][tag]
                require(old['found']==row['found'] and old['after']==row['selected'],'Wrong address')
                if rule=='Guard':
                    ref=old
                    cost=ref['Guard']
                else:
                    ref=s['methods'][rule]['present' if tag=='present' else 'missing']
                    cost=ref['cost']
                require(row['good']==ref['correct'] and row['opens']==ref['opened'],'Wrong choice')
                require(abs(result['base']-row['saved']-cost)<1.e-6,'Wrong cost')
        if method=='W64':
            samples=result['samples']=[]
            # First five cases in saved trial order in each category.
            for label,mask in [('Helpful recovery',present&correct&~keep['Guard']&keep['Joint4']&(gain>0)),
                               ('Correct but costly',present&correct&keep['Joint4']&(gain<0)),
                               ('False match',~present&keep['Joint4']&(gain<0)),
                               ('Missed opportunity',present&correct&~keep['Joint4']&(gain>0))]:
                rows=np.flatnonzero(mask)[:5]
                require(len(rows)==5,'Missing examples')
                for i in rows:
                    t=text[queries[i]]
                    samples.append(dict(label=label,question=int(queries[i])+1,chosen=render(records[winner[i]]),
                        context=render(t[160:256]),continuation=render(t[256:]),correct=bool(correct[i]),
                        available=bool(present[i]),gain=float(gain[i]),accept=[k for k,v in keep.items() if v[i]]))
    return result


if __name__=='__main__':
    data=build(Path(sys.argv[1]))
    page=layout('From a match to a better prediction','Using older text',
                (HERE/'admission.html').read_text(),data,(HERE/'admission.js').read_text())
    Path(sys.argv[2]).write_text(page)
