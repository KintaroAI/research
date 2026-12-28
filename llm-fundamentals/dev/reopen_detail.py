"""F141. Descriptive breakdowns of when competition produced a handoff."""
from pathlib import Path
import sys

import numpy as np

from reopen_score import events, METHODS, emitted


def alerts(routes, entropy_only, bpc, busy):
    calls, more, switches = events(routes,busy)
    first = np.where(calls.any(2), calls.argmax(2), 96)
    for j in (1,2,3):
        print(METHODS[j], 'first call at 32 observed, later, never',
              (first[:,j]==0).sum(), ((first[:,j]>0)&(first[:,j]<96)).sum(), (first[:,j]==96).sum(),
              'predictions with both', (routes[:,j]==2).sum(), 'reentries', more[:,j].sum(),
              'switches', switches[:,j].sum(), 'switched twice or more', (switches[:,j].sum(1)>1).sum())
    for label,mask in [('earlier',first[:,3]<first[:,2]),('same',first[:,3]==first[:,2]),
                       ('later',first[:,3]>first[:,2])]:
        gap = bpc[mask,3]-bpc[mask,2]
        print('Confidence vs Error',label,'n',len(gap),'improved',(gap<0).sum(),
              'worse',(gap>0).sum(),'bits saved',round(-96*gap.sum(),4))
    early = first[:,3]<first[:,2]
    if early.any():
        assert entropy_only[np.flatnonzero(early),first[early,3]].all()


def transition(label, loss, route, busy, incoming):
    """A true reopening requires both earlier, then outgoing alone at the change."""
    calls, more, switches = events(route,busy)
    after = loss[:,:,32:]
    for j in (1,2,3):
        alone = route[:,j,31]==1-incoming
        joint = route[:,j,32:]==2
        correct = route[:,j,32:]==incoming[:,None]
        touched = (joint|correct).any(1)
        yes = correct.any(1)
        restart = more[:,j,32:].any(1)
        won = np.where(incoming==busy,after[:,4].sum(1)<after[:,5].sum(1),
                       after[:,5].sum(1)<after[:,4].sum(1))
        for e in np.flatnonzero(alone & correct[:,-1] & restart):
            print(label,METHODS[j],'recovered episode',e,'calls',np.flatnonzero(calls[e,j])+33,
                  'handoffs',np.flatnonzero(switches[e,j])+33)
        print(label,METHODS[j],'outgoing solo at 64',alone.sum(),'both',(route[:,j,31]==2).sum())
        for mark,mask in [('needs reentry',alone & calls[:,j,:32].any(1)),('outgoing alone',alone)]:
            if not mask.any():
                continue
            print(' ',mark,mask.sum(),'incoming better',(mask&won).sum(),
                  'ever used',(mask&touched).sum(),'ever solo',(mask&yes).sum(),
                  'reopened',(mask&restart).sum(),'ending on incoming',(mask&correct[:,-1]).sum())
        print('  all: ending on incoming',correct[:,-1].sum(),'ended shared',joint[:,-1].sum(),
              'switches to either',switches[:,j,32:].sum(),
              'loss by 16 targets',np.round(after[:,j].reshape(-1,4,16).mean((0,2)),5))


def inspect(folder):
    with np.load(folder/'schedule.npz') as data:
        mixed = (~data['play_A']).astype(int)
        play = data['changed'][:,64:]
    with np.load(folder/'scores.npz') as data:
        bpc = data['bpc']
        routes = data['routes']
        triggers = data['entropy_only']
        loss, tracks = data['splice_loss'], data['splice_routes']
    rows = np.arange(96)
    times = play.argmax(1)
    busy = np.empty(96,int)
    first = rows, mixed, times
    traces = np.empty((96,128,2))
    for e,k in enumerate(mixed):
        with np.load(folder/f"{e:02}{'AB'[k]}.npz") as z:
            busy[e] = z['busy']
            traces[e] = z['raw'][times[e]+64]
    parts = emitted(traces,routes[first])
    np.testing.assert_allclose(parts.mean(2),bpc[first][:,:4],rtol=0,atol=1e-9)
    print('Always, Second, Error, Confidence. Extra first loss vs Always contributed by each block')
    print(((parts-parts[:,[0]])/96).reshape(96,4,3,32).sum(-1).mean(0))
    # Attribute the paid excess to disjoint phases of the first return.
    started, more, switched = events(routes[first],busy)
    calls = started.cumsum(2)
    joint = routes[first]==2
    for j in (1,2,3):
        parts_of_call = calls[:,j]
        prior = np.column_stack([busy,routes[first][:,j,:-1]])
        print(METHODS[j], 'first reentries from quiet',
              (more[:,j] & (prior==1-busy[:,None])).sum(),
              'later changes of solo reader', ((parts_of_call>1)&switched[:,j]).sum())
        first_joint = (parts_of_call==1)&joint[:,j]
        masks = [parts_of_call==0,first_joint,(parts_of_call>0)&~joint[:,j],
                 (parts_of_call>1)&joint[:,j]]
        gap = parts[:,j]-parts[:,0]
        phases = np.stack([np.where(m,gap,0).sum(1)/96 for m in masks],axis=1)
        np.testing.assert_allclose(phases.sum(1),gap.mean(1),rtol=0,atol=1e-10)
        for label,pick in [('all',rows>=0),('2702',rows//8%2==0),('2703',rows//8%2==1)]:
            print(METHODS[j],label,'first excess before call, first joint, later solo, rejoined',
                  phases[pick].mean(0).round(7))
    for label,mask in [('First',play & (play.cumsum(1)==1)),('All returns',play),('Stories',~play)]:
        i,t = np.nonzero(mask)
        ix = i,mixed[i],t
        print(label,'n',len(i), 'quiet suffix wins',(bpc[ix][:,5] < bpc[ix][:,4]).sum())
        alerts(routes[ix],triggers[ix],bpc[ix],busy[i])
    for seed in (2702,2703):
        which = (rows//8%2+2702)==seed
        excess = bpc[first][:,:4]-bpc[first][:,[0]]
        gaps = np.array([excess[which & (rows//8!=k)].mean(0) for k in np.unique(rows[which]//8)])
        print(seed,'first excess range removing each pair',gaps.min(0),gaps.max(0))
    for j in (2,3):
        gap = bpc[first][:,j]-bpc[first][:,1]
        for i in (gap.argmin(),gap.argmax()):
            print('First vs Second',METHODS[j],'episode',i,'delta',gap[i],
                  'costs',bpc[first][i,1:4], 'also active after observed',
                  [int(32+np.flatnonzero(r==2)[0]) if 2 in r else None for r in routes[first][i,1:]])
    for label,k,incoming in [('StoryToPlay',1-mixed,1-busy),('PlayToStory',mixed,busy)]:
        transition(label,loss[rows,k],tracks[rows,k],busy,incoming)


if __name__ == '__main__':
    inspect(Path(sys.argv[1]))
