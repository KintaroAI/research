"""F660. Census of all unordered pairings of the twelve practiced people.

Archive order is pair, color, actor order, verb. The original model batches
put order before verb in the innermost loop (offsets 0, 2, 1, 3). Neither
labels nor checkpoint outcomes enter the choice of pairs or batches.
"""
from collections import Counter
from itertools import combinations
import unittest

import numpy as np

from memory_boxes import PEOPLE, COLORS, partition
from .audit import require
from .read_cases import grammar


PRACTICED = (("Tim","John"),("Sam","Amy"),("Amy","Emma"),("Bob","Max"),
             ("Tom","Ben"),("Tim","Rose"),("Jane","Max"),("Kate","Amy"))
QUESTIONS = ("Who gave the box? Reply with just the person's name.",
             "Who received the box? Reply with just the person's name.")
COUNTS = dict(actors=12,original=8,new=58,unused=37,outside=21,pilot=9,test=12,
              events=2112,requests=4224,train_replay=2688,red=32,varied=128)


def grid():
    """Partition order fixes the first eight and the rest of the census."""
    active = {name for pair in PRACTICED for name in pair}
    pairs,events = [],[]
    for split in ("train","pilot","test"):
        for index,(a,b) in enumerate(partition(PEOPLE,split)):
            if not {a,b}<=active:
                continue
            pool = "outside" if split!="train" else "original" if index<8 else "unused"
            pairs.append(dict(names=[a,b],split=split,index=index,pool=pool))
            for color in COLORS:
                for x,y in ((a,b),(b,a)):
                    events.extend((f"{x} gave the {color} box to {y}.",
                                   f"{x} received the {color} box from {y}."))
    require(len(active)==12 and tuple(tuple(p["names"]) for p in pairs[:8])==PRACTICED and
            len(pairs)==66 and {tuple(sorted(p["names"])) for p in pairs}==
            set(combinations(sorted(active),2)),"unpaired census")
    require(Counter(p["pool"] for p in pairs)==dict(original=8,unused=37,outside=21) and
            Counter(p["split"] for p in pairs)==dict(train=45,pilot=9,test=12) and
            len(set(events))==len(events)==2112,"archive coverage")
    return dict(pairs=pairs,colors=list(COLORS),events=events,questions=list(QUESTIONS))


def group(color):
    """Indices for one color in pair, verb, actor-order layout."""
    require(0<=color<8,"color index")
    return (32*np.arange(66,dtype=np.int64)[:,None]+4*color+[0,2,1,3]).ravel()


def batches():
    """Exactly 66 batches of 32. Keep all 8 old groups intact and first."""
    ids = np.stack([group(c) for c in range(8)])
    return np.concatenate((ids[:,:32],ids[:,32:].reshape(-1,32)))


def fixtures():
    archive = grid()
    ids = batches()
    require(ids.dtype==np.int64 and ids.shape==(66,32) and
            np.array_equal(np.sort(ids.ravel()),np.arange(2112)) and
            np.array_equal(np.sort(ids[:8].ravel()),np.arange(256)) and
            np.array_equal(ids[:,::2]^2,ids[:,1::2]),"batches or reversals")
    for c in range(8):
        target = [32*p+4*c+2*o+v for p in range(8) for v in range(2) for o in range(2)]
        require(ids[c].tolist()==target,"F654 batch")
    truth = np.array([grammar(e) for e in archive["events"]])
    j = np.arange(len(truth))
    require(np.array_equal(truth[j^2],truth[:,::-1]) and
            np.array_equal(truth[j^1],truth[:,::-1]) and
            np.array_equal(truth[j^3],truth),"role mapping")
    for shortcut in (truth[j & ~2], truth[j & ~1], truth[:,[0,0]]):
        correct = shortcut==truth
        require(2*correct.sum()==truth.size and not correct.reshape(-1,8).all(1).any(),
                "shortcut ceiling")
    require(not (truth[j^2]==truth).any(),"reversed event")
    return dict(pairs=66,events=2112,requests=4224,batches=66,controls=4)


class HeldPairs(unittest.TestCase):
    def test_eligibility(self):
        self.assertEqual(fixtures(),dict(pairs=66,events=2112,requests=4224,batches=66,controls=4))


if __name__=="__main__":
    unittest.main()
