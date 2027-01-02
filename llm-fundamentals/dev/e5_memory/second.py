"""F633. One paid lookup within each pair, using first-path scores only."""
from collections import deque
from statistics import median

import numpy as np

from .audit import require


POLICIES = ("Low","Small","High","Large","First","Coin")
SCHEDULES = 64


def orders(count):
    require(count%2==0,"even request count")
    rng = np.random.default_rng(633)
    pi = np.stack([rng.permutation(count) for _ in range(SCHEDULES)])
    toss = np.random.default_rng(634).integers(0,2,size=(SCHEDULES,count//2))
    return pi,toss


class Rolling:
    """The score of the second arrival in a pair cannot change either choice."""
    def __init__(self):
        self.top = deque(maxlen=64)
        self.gap = deque(maxlen=64)
        self.next = None

    def observe(self,scores):
        top = float(scores[0])
        gap = top-float(scores[1])
        if self.next is not None:
            answer = self.next
            self.next = None
        else:
            if not self.top:
                answer = (True,)*4
            else:
                a,b = median(self.top),median(self.gap)
                answer = (top<a,gap<b,top>a,gap>b)
            self.next = tuple(not k for k in answer)
        self.top.append(top)
        self.gap.append(gap)
        return answer


def schedule(scores,sequence,toss):
    """Offline evaluation, calling observe exactly once as each request arrives."""
    gate = Rolling()
    spends = np.empty((len(POLICIES),len(sequence)),dtype=bool)
    for j,i in enumerate(sequence):
        spends[:4,i] = gate.observe(scores[i])
        spends[4,i] = j%2==0
        spends[5,i] = j%2==toss[j//2]
    require(gate.next is None and
            np.all(spends[:,sequence].reshape(len(spends),-1,2).sum(2)==1),"budget drift")
    return spends
