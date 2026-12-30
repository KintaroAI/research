"""Check the two memory views and build an offline, token-by-token replay."""
from pathlib import Path
import sys
import numpy as np
from site_core import HERE,experiment,checked,require,layout,read

PINS={386:('confirm','879bf2f82a379ea64bd62047551407f6908c31fbf7bf0cbc51a38d29ec3b8593'),
      391:('hedge','b0c58101c95cc584eb5dcae863890256fc4b2ecc6c4be049e4ba9c582c24154e'),
      392:('donor','f0a3fc166c5956c9446bcdcce7bbbc14fe8d51b3f2c446d8234f6721b3f9614e')}
NAMES={'Tree':'Learned search','Rare':'Literal search','Rotate':'Swapped halves',
       'Swap':'Another winner','Fill':'Random passage'}


def collect(root):
    archives={n:experiment(root,n,*v) for n,v in PINS.items()}
    folder,r,c=archives[392]
    require(c['f391']==PINS[391][1] and c['f386']==PINS[386][1],'Unexpected decision traces')
    with np.load(checked(folder/'reads.npz',r['raw']['reads'])) as z:a=dict(z)
    d,s,u=archives[386]
    f=root/'llm-fundamentals/exp_00257/001_corpus'
    checked(f/'verified.json',u['f257'])
    spec=read(checked(f/'setup.json',read(f/'verified.json')['setup']))
    vocab=[bytes.fromhex(x) for x in read(checked(f/'pieces.json',spec['artifacts']['pieces.json']))]
    def decode(ids):return b''.join(vocab[i] for i in ids).decode(errors='replace')
    plan=read(checked(d/'source.json',u['source']))
    with np.load(checked(d/'panel.npz',plan['panel'])) as z:
        w=z['active'][256:]
        memory=np.concatenate((w[:,:64],z['fill'][256:]))
    with np.load(checked(d/'bank.npz',s['raw']['bank'])) as z:order=z['query'].ravel()
    groups=['present','missing']
    for label in groups:np.testing.assert_array_equal(order[a[label]],np.arange(3840))
    costs=a['suffix']
    metrics={}
    for name in NAMES:
        gate=a['literal' if name=='Rare' else 'accepted']
        ratio=np.exp2(costs-a[name])
        prior=np.where(gate,.75,.0625)
        for rule,gain in [('Soft',np.log2(1-prior+prior*ratio.prod(1))),
                          ('Hard',np.log2(ratio).sum(1)*gate),
                          ('Half',np.log2(.5+.5*ratio).sum(1)*gate)]:
            totals=[float(gain[a[tag]].mean()/32) for tag in groups]
            key=name+rule
            for tag,v in zip(groups,totals,strict=True):
                require(abs(r['methods'][key][tag]['saved']-v)<1e-12,'Bad mixture total')
            metrics[key]=totals
    q,t,_=archives[391]
    with np.load(checked(q/'386.npz',t['raw']['386'])) as z:
        gain=(costs-z['Soft']).sum(1)
        trace=z['wSoft']
    accepted=a['accepted']
    good=a['TreeIndex']==order
    choices=[]
    for group,condition in [('Right source',good&accepted),('Different source',~good&accepted),
                            ('Declined',~accepted)]:
        for word,subset in [('helps',gain>1),('hurts',gain<-.1)]:
            candidates=a['present'][condition[a['present']]&subset[a['present']]]
            for j in candidates[:3]:choices.append((group+' · '+word,int(order[j])))
    require(len(choices)>=12,'Expected informative examples')
    examples=[]
    for label,id_ in choices:
        item=dict(title=label+' · '+str(id_+1),text=decode(w[id_,160:256]),
                  next=[decode([i]) for i in w[id_,256:]],actual=decode(w[id_,:64]))
        for which in groups:
            j=int(a[which][id_])
            event=item[which]=dict(short=costs[j].tolist(),trace=trace[j].tolist(),end=float(gain[j]))
            for name in NAMES:
                loc=int(a[('Tree' if name=='Rotate' else name)+'Index'][j])
                words=memory[loc]
                picked=bool(a['literal' if name=='Rare' else 'accepted'][j])
                if name=='Rotate':words=np.roll(words,32)
                event[name]=dict(bits=a[name][j].tolist(),accept=picked,right=loc==id_,text=decode(words))
        examples.append(item)
    return dict(names=NAMES,examples=examples,metrics=metrics)


if __name__=='__main__':
    data=collect(Path(sys.argv[1]))
    dest=Path(sys.argv[2])
    dest.write_text(layout('How much should memory count?','Two views · F386, F391 and F392',
                    (HERE/'mixture.html').read_text(),data,(HERE/'mixture.js').read_text()),encoding='utf8')
    print(len(data['examples']),'paired examples and all 15 comparisons checked')
