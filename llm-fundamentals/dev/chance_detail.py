"""Describe F140's late calls, keeping the earlier errors in each score."""
from pathlib import Path
import json
import sys

import numpy as np

from chance_page import details


def inspect(out):
    summary = json.loads((out/'summary.json').read_text())
    events = details(out, summary)
    with np.load(out/'schedule.npz') as z:
        lane = (~z['play_A']).astype(int)
        changed = z['changed']
    with np.load(out/'scores.npz') as z:
        bpc, calls, prob = z['bpc'], z['call'], z['blind_p']
        work = z['forecasts']
    e = np.arange(96)
    post = np.arange(320) >= 64
    first = changed & (changed.cumsum(axis=1)==1)
    prior = np.empty(96,int)
    quiet = np.empty((96,320),bool)
    for i,k in enumerate(lane):
        with np.load(out/f"{i:02}{'AB'[k]}.npz") as z:
            quiet[i] = z['updates'] != z['busy']
            prior[i] = quiet[i,:first[i].argmax()].sum()
    print('Always, Prefix, Invite, Second, Blind, Busy, Quiet')
    print('Matched story differences',summary['groups']['all']['paired'])
    print('Quiet writes on returns, ordinary stories',quiet[changed].sum(),
          quiet[~changed & post].sum())
    untouched = first & (prior == 0)[:,None]
    print('No quiet writes before first return',untouched.sum())
    for name,which,k in [('Untouched',untouched,lane),('First',first,lane),
                         ('Later',changed & ~first,lane),('All',changed,lane),
                         ('Mixed',np.broadcast_to(post,changed.shape),lane),
                         ('Story',~changed & post,lane),('Plain',np.broadcast_to(post,changed.shape),1-lane)]:
        i,t = np.nonzero(which)
        scores = bpc[i,k[i],t]
        bill = work[i,k[i],t]
        call = calls[i,k[i],t]
        late = call==64
        change = scores[late,3]-scores[late,2]
        print(name,len(i),'loss',scores.mean(0).round(7),'excess',(scores-scores[:,[0]]).mean(0).round(7))
        print('Quiet better on suffix',(scores[:,6]<scores[:,5]).sum(),
              'skips',(call!=32).sum(),'late',late.sum(),'expected blind',prob[i[call!=32]//8].sum())
        print('Improved, worsened, tied',(change<0).sum(),(change>0).sum(),(change==0).sum(),
              'net bits saved',round(-96*change.sum(),4),'extra forecasts',(bill[:,3]-bill[:,2]).sum())
    blocks = np.array([[event['blocks'] for event in seq] for seq in events])
    # Compare each block against Always. Normalize by the whole 96-character suffix.
    gaps = (blocks[:,:,1:]-blocks[:,:,[0]])/96
    for i, seq in enumerate(events):
        for j, event in enumerate(seq):
            if event['call']==32:
                continue
            a,b,_ = gaps[i,j]
            assert a[0]==b[0]
            print('Episode %02d return %d call %d'%(i,j+1,event['call']),
                  'busy losses',np.round(event['seen'],5),'thresholds',np.round(event['cuts'],5),
                  'Invite gap, Second gap, first block, last two',np.round([a.sum(),b.sum(),b[0],b[1:].sum()],6))
    for seed in (2702,2703,None):
        include = e//8%2+2702==seed if seed else e>=0
        for s in (slice(0,1),slice(1,8),slice(0,8)):
            gap = gaps[include,s]
            print('Seed',seed,'returns',s,'Invite, Second, Blind by block',gap.mean((0,1)).round(7))
        leave = np.stack([gaps[include & (e//8!=p),0].sum(2).mean(0)
                          for p in np.unique(e[include]//8)])
        print('First excess omitting one fitted pair',leave.min(0).round(7),leave.max(0).round(7))


if __name__ == '__main__':
    inspect(Path(sys.argv[1]))
