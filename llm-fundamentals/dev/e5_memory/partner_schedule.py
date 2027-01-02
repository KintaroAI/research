"""F664. Rotate partners while preserving the F648 actor degrees every update."""
from collections import Counter
from itertools import combinations
from functools import lru_cache

import numpy as np
import torch

from . import colors,held_pairs
from .audit import require


def eligible():
    pairs = held_pairs.grid()["pairs"]
    bank = {p["index"]:tuple(p["names"]) for p in pairs if p["split"]=="train"}
    require(len(bank)==45 and tuple(bank[i] for i in range(8))==held_pairs.PRACTICED,
            "train-only partner pool")
    return bank


@lru_cache(maxsize=1)
def graphs():
    """Enumerate every simple eight-edge set with the prescribed incidence counts."""
    bank = eligible()
    counts = Counter(n for pair in held_pairs.PRACTICED for n in pair)
    around = {x:sorted((i,y) for i,names in bank.items() for a,y in (names,names[::-1])
                       if a==x) for x in counts}

    def visit(left,edges):
        if not left:
            yield tuple(sorted(edges))
            return
        x = min(left,key=lambda n:(len(around[n])-left[n],n))
        for choice in combinations([(i,y) for i,y in around[x] if y in left],left[x]):
            rem = left.copy()
            del rem[x]
            for _,y in choice:
                rem[y] -= 1
                if not rem[y]:
                    del rem[y]
            yield from visit(rem,edges+[i for i,_ in choice])

    result = np.array(sorted(visit(counts,[])),dtype=np.int64)
    require(result.ndim==2 and result.shape[1]==8 and set(result.ravel())==set(bank)
            and np.array_equal(result[0],np.arange(8)),"legal degree-preserving sets")
    result.setflags(write=False)
    return result


def cycles():
    """Maximize new partners first. Break ties by exposure then lexicographic set."""
    options = graphs()
    seen = np.zeros(84,np.int64)
    rng = np.random.default_rng(664)
    chosen = [options[0]]
    seen[chosen[0]] += 1
    for _ in range(127):
        penalty = 1025*(seen>0)+seen
        selected = options[penalty[options].sum(1).argmin()]
        seen[selected] += 1
        chosen.append(rng.permutation(selected))
    return np.stack(chosen)


def schedule():
    stream = colors.schedule().clone()
    rows = torch.from_numpy(cycles()).repeat_interleave(8,0).repeat_interleave(4,1)
    stream[:,:,0] = 32*rows+stream[:,:,0]%32
    return stream


def validate(s):
    old = colors.schedule()
    require(s.shape==old.shape and s.dtype==torch.int64 and s.device.type=="cpu" and
            torch.equal(s[:,:,1],old[:,:,1]) and torch.equal(s[:,:,0]%32,old[:,:,0]%32)
            and torch.equal(s[:8],old[:8]),"unaligned request layout")
    slots = s.numpy()[:,:,0]//32
    seq = slots[::8,::4]
    require(np.array_equal(slots,seq.repeat(8,axis=0).repeat(4,axis=1)) and
            np.array_equal(seq,cycles()),"schedule is not the frozen rotation")
    bank = eligible()
    expected = Counter(n for pair in held_pairs.PRACTICED for n in pair)
    require(set(seq.ravel())==set(bank) and all(len(set(row))==8 and
            Counter(x for i in row for x in bank[i])==expected for row in seq),"degree or coverage")
    counts = np.bincount(seq.ravel(),minlength=84)
    request = np.bincount((2*s[:,:,0]+s[:,:,1]).numpy().ravel(),minlength=84*64).reshape(84,8,4,2)
    require((request[:,:4]==counts[:,None,None,None]).all() and not request[:,4:].any(),
            "pair by color, direction and role")
    return dict(options=len(graphs()),cycles=len(seq),pairs=len(bank),actors=len(expected),
                requests=int(request.sum()),distinct=int(np.count_nonzero(request)),
                exposures=counts.tolist(),actor_degree=dict(expected))
