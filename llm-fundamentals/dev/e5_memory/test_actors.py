"""F650. Synthetic checks of the role-independent repair and control banks."""
import unittest

import numpy as np

from .actors_cases import ARMS, banks, donors


def examples(single=False):
    # Successive groups deliberately share actors across opposite slot positions.
    pattern = [(0,1),(1,2),(3,4),(0,4),(1,3),(2,4)]
    rows,people = [],[]
    for group in range(96):
        pair = pattern[0] if single else pattern[group%len(pattern)]
        for x,y in (pair,pair[::-1]):
            for direction in (0,1):
                rows.append([100+x,31+direction,7,500+group,8,62-direction,910-13*y,9])
                people.append((x,y))
    truth = np.asarray(rows,dtype=np.int64)
    predicted = truth.copy()
    predicted[:,[0,1,3,5,6]] += 2000
    return predicted,truth,people


def check(ok,where):
    if not ok:
        raise AssertionError(where)


def fixtures():
    predicted,truth,actors = examples()
    before = predicted.copy(),truth.copy()
    paths = donors(truth)
    want = {k:[] for k in ("Reverse","Disjoint","Flip")}
    for i,(x,y) in enumerate(actors):
        want["Reverse"].append(next(j for j,pair in enumerate(actors)
            if pair==(y,x) and truth[j,3]==truth[i,3] and truth[j,1]==truth[i,1]))
        want["Flip"].append(next(j for j,pair in enumerate(actors)
            if pair==(x,y) and truth[j,3]==truth[i,3] and truth[j,1]!=truth[i,1]))
        ordered = list(range(i+1,len(truth)))+list(range(i))
        want["Disjoint"].append(next(j for j in ordered if truth[i,1]==truth[j,1]
            and x not in actors[j] and y not in actors[j]))
    check(want["Disjoint"][0]==8 and want["Disjoint"][-1]<383,"cross-slot overlap and wrap")
    check(paths.keys()==want.keys() and all(paths[k].dtype==np.int64 and
          paths[k].tolist()==rows for k,rows in want.items()),"donors")

    masks = dict(Open=(),Text=tuple(range(8)),Actors=(0,6),First=(0,),Second=(6,),
                 Verb=(1,),Prep=(5,),Direction=(1,5),Both=(0,1,5,6),
                 Reverse=(0,6),Disjoint=(0,6),Flip=(0,1,5,6))
    result = banks(predicted,truth)
    check(tuple(result)==tuple(masks)==ARMS,"arm order")
    for arm,mask in masks.items():
        expected = predicted.copy()
        for j in mask:
            donor = arm in ("Reverse","Disjoint") or (arm=="Flip" and j in (1,5))
            expected[:,j] = truth[want[arm],j] if donor else truth[:,j]
        check(np.array_equal(expected,result[arm]) and result[arm].dtype==np.int64,(arm,"mask"))
        check(all(not np.shares_memory(result[arm],x) for x in (predicted,truth)) and
              all(not np.shares_memory(result[arm],x) for k,x in result.items() if k!=arm),
              (arm,"independent banks"))
    check(np.array_equal(before[0],predicted) and np.array_equal(before[1],truth),"input mutation")

    reverse,flip = truth.copy(),truth.copy()
    reverse[:2,6] = 400
    flip[1::4,5] = flip[::4,5]
    cases = [(predicted.astype(np.int32),truth),(predicted,truth[:-1]),(predicted,reverse),
             (predicted,flip),(predicted,examples(single=True)[1])]
    for i,(p,t) in enumerate(cases):
        try:
            banks(p,t)
        except ValueError:
            continue
        raise AssertionError(("accepted invalid archive",i))
    return dict(masks=len(masks),donors=len(want),invalid=len(cases))


class TestRepair(unittest.TestCase):
    def test_masks(self):
        self.assertEqual(fixtures(),dict(masks=12,donors=3,invalid=5))

    def test_noop(self):
        _,truth,_ = examples()
        result = banks(truth,truth)
        for arm in ARMS:
            if arm in ("Disjoint","Reverse","Flip"):
                self.assertTrue((result[arm]!=truth).any(1).all())
            else:
                self.assertTrue(np.array_equal(result[arm],truth))


if __name__=="__main__":
    unittest.main()
