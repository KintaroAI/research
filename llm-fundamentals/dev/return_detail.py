"""Describe the access errors already recorded by F139, without changing the policies."""
import json
from pathlib import Path
import sys

import numpy as np


def inspect(out):
    report = json.loads((out/'summary.json').read_text())
    with np.load(out/'schedule.npz') as z:
        times = np.nonzero(z['changed'])[1].reshape(96,8)
        lane = (~z['play_A']).astype(int)
    ix = (np.arange(96)[:,None], lane[:,None], times)
    with np.load(out/'scores.npz') as z:
        bpc, calls, winner, shared = (z[k][ix] for k in ('bpc','calls','winner','shared'))
        # Pair only unchanged ordinary passages. The control also contains
        # eight replaced stories and those do not belong in this difference.
        grid = np.arange(96)[:,None], np.arange(320)[None,:]
        keep = np.broadcast_to(grid[1]>=64, (96,320)).copy()
        keep[grid[0],times] = False
        rows, cols = np.nonzero(keep)
        values = z['bpc']
        matched = values[rows,lane[rows],cols]-values[rows,1-lane[rows],cols]
        assert matched.shape == (96*248,5)
        print('Matched story gaps, sparse minus control',matched.mean(0))
        print('Episode mean range',matched.reshape(96,248,5).mean(1).min(0),
              matched.reshape(96,248,5).mean(1).max(0))
    extra = bpc-bpc[:,:,[0]]
    quiet = np.zeros(96,int)
    prefixes = np.zeros((96,8,2))
    levels = np.zeros(96)
    remaining = np.zeros((96,8))
    updates = np.zeros((96,8),bool)
    block_cost = np.zeros((96,8,3))
    ordinary_writes = np.zeros((96,3),int)
    for e in range(96):
        with np.load(out/f'{e:02}{"AB"[lane[e]]}.npz') as z:
            busy = int(z['busy'])
            levels[e] = float(z['cutoff'])
            quiet[e] = 1-busy
            raw = z['raw'][times[e]]
            prefixes[e] = raw[:,:32].mean(axis=1,dtype=float)[:,[busy,1-busy]]/np.log(2.)
            writes = z['updates']!=busy
            updates[e] = writes[times[e]]
            block_cost[e] = raw[:,32:,busy].reshape(8,3,32).mean(2,dtype=float)/np.log(2.)
            ordinary_writes[e,0] = writes[:times[e,0]].sum()
            ordinary_writes[e,1] = writes[64:].sum()-writes[times[e]].sum()
            for j, x in enumerate(raw):
                d = int(shared[e,j])
                k = winner[e,j]
                remaining[e,j] = (x[32+d:,k].sum(dtype=float)-x[32+d:,1-k].sum(dtype=float))/np.log(2.)
        with np.load(out/f'{e:02}{"BA"[lane[e]]}.npz') as z:
            ordinary_writes[e,2] = (z['updates'][64:]!=busy).sum()
    np.testing.assert_array_equal(updates.sum(0), report['groups']['all']['wins'])
    untouched = ordinary_writes[:,0] == 0
    print('Quiet reader with no new updates. First return suffix wins and average BPC by policy',
          int((bpc[untouched,0,4] < bpc[untouched,0,3]).sum()), bpc[untouched,0].mean(0))
    for e in np.flatnonzero(calls[:,0]==1):
        print('Omitted',e,'busy BPC by subsequent block of 32',block_cost[e,0].round(6))
    print('Quiet writes before first',np.bincount(ordinary_writes[:,0]))
    print('Quiet writes on sparse ordinary and plain',ordinary_writes[:,1:].sum(0))
    print('First-return failures by episode, 0-based. Losses in bits per character.')
    print('Episode, prefix busy / quiet, cutoff, invited, shared suffix, Always, Prefix, Invite, busy, quiet')
    for e in range(96):
        if calls[e,0]==1 or max(extra[e,0,1:3])>.03:
            print(e, prefixes[e,0].round(5), round(levels[e],5), int(calls[e,0]-1),
                  shared[e,0], bpc[e,0].round(6))
    for seed in (2702,2703,None):
        rows = (np.arange(96)//8%2+2702)==seed if seed else np.ones(96,bool)
        print('Seed',seed,'prefix wins, readers, exposure and stories')
        group = report['groups'][str(seed) if seed else 'all']
        for part in ('First','Later','Story','Plain'):
            x = np.array(group[part])
            print(part, x.round(6), (x-x[0]).round(6), group['calls'][part])
        print('Saved',group['saved'])
        for s in (slice(0,1),slice(1,8)):
            gap = extra[rows,s]
            omit = calls[rows,s]==1
            miss = winner[rows,s]!=quiet[rows,None]
            print('N',omit.size, 'omissions',omit.sum(), 'prefix busy',miss.sum(),
                  'both', (omit&miss).sum(), 'quiet suffix wins', (gap[:,:,4]<gap[:,:,3]).sum())
            print('Contributions of omitted, invited to Invite gap',
                  np.round([gap[:,:,2][mask].sum()/omit.size for mask in (omit,~omit)],7))
            print('Over 0.03 per individual passage, Prefix / Invite', (gap[:,:,1:3]>.03).sum((0,1)))
            print('Among invited, both to end', (shared[rows,s]==96).sum(),
                  'released onto worse suffix remainder',((remaining[rows,s]>0)&~omit).sum())
        pairs = np.unique(np.nonzero(rows)[0]//8)
        if seed:
            leave = np.stack([extra[rows & (np.arange(96)//8!=p),0,1:3].mean(0) for p in pairs])
            print('Omit one pair, first gap range',leave.min(0).round(6),leave.max(0).round(6))
    for j, v in enumerate(extra.mean(0)):
        print('Return',j+1,'mean gaps',v.round(6))


if __name__ == '__main__':
    inspect(Path(sys.argv[1]))
