"""F645. Exclusive bridge switches, equal displacement and capacity fixtures."""
import random
import unittest

from memory_eval import metrics
from memory_eval.schema import Query
from .audit import require
from .expand import ARMS, READS, select
from .links import prepare


def paired(names, order, reverse):
    # Rank coordinates A, B, fallback, displaced fallback, D0, D1, X, Y, Z ...
    # never encode the physical address. The same semantic ranks apply after reversal.
    def trial(bridge=4, first=6, other=8):
        pointers = {0:bridge, 1:other, 4:first, 5:7}
        records = [None]*len(order)
        for j,i in enumerate(order):
            text = "near " + names[pointers[j]] if j in pointers else "irrelevant words"
            records[i-1] = names[j] + "\n" + text
        row,_ = select(prepare(records), "Which place?", order, reverse)
        a,b,c,f = order[:4]
        d = order[bridge]
        require(row["entrant"] == d and row["victim"] == c and
                row["ranking"]["Link"] == [a,d,b,c] and row["protected"] == [a,d,b],
                "fixed source grid")
        for key,source,pos in (("Follow",d,first if bridge == 4 else 7), ("Parallel",b,other)):
            trace = row[key]
            goal = order[pos]
            require(trace["source"] == source and trace["named"] == trace["matches"] == [goal] and
                    trace["pick"] == goal and row["ranking"][key] == [a,d,b,goal], "target")
            require(trace["rank"] == f and row["ranking"][key+"Rank"] == [a,d,b,f],
                    "rank control")
            decoy = trace["shift"]
            require(decoy in order[10:] and row["ranking"][key+"Shift"] == [a,d,b,decoy],
                    "shifted decoy")
        return row

    x,y = order[6:8]
    for left,right,active in ((trial(), trial(first=7), "Follow"),
                              (trial(first=8,other=6), trial(first=8,other=7), "Parallel")):
        still = next(k for k in READS if k != active)
        require(left[still] == right[still] and
                left["ranking"][still] == right["ranking"][still] and
                set(left["ranking"][active]) ^ set(right["ranking"][active]) == {x,y},
                "exclusive destination switch")
    before,after = trial(), trial(bridge=5)
    require(before["Parallel"]["pick"] == after["Parallel"]["pick"] and
            set(before["ranking"]["Follow"]) ^ set(after["ranking"]["Follow"])
            == {order[4],order[5],x,y}, "exclusive bridge switch")


def edge_cases():
    checks = []
    def test(ok, name):
        require(ok, name)
        checks.append(name)

    def sample(pointers, question="Where?", titles=None, n=12, titled=True):
        records = [f"Name{i}\n{pointers.get(i,'other')}" for i in range(1,n+1)]
        for i,t in (titles or {}).items():
            records[i-1] = t + "\n" + pointers.get(i,"other")
        return select(prepare(records, titled=titled),question,list(range(1,n+1)))[0]

    question = sample({1:"Name5",5:"name6 Name7 Name8x"}, "Where is Name6?")
    test(question["asked"] == [6] and question["Follow"]["matches"] == [7],
         "question exclusion and whole words")
    repeats = sample({1:"Name5 Name2", 5:"Name5 Name2 Name1"})
    test(repeats["Follow"]["named"] == [2,5] and repeats["Follow"]["matches"] == [],
         "anchor repeats")
    duplicate = sample({1:"Name5", 5:"name7"}, titles={6:"ＮＡＭＥ７ (film)"})
    test(duplicate["Follow"]["pick"] == 6 and 7 not in duplicate["eligible"],
         "one normalized representative")
    fallback = sample({2:"Name7"})
    test(fallback["entrant"] is None and fallback["Follow"] == fallback["Parallel"] and
         fallback["ranking"]["Follow"] == fallback["ranking"]["Parallel"] == [1,2,3,7],
         "no new source")
    for n,body in ((2,"Name5 Name6"),(3,"Name5 Name6 Name7")):
        blocked = sample({1:body, 5:"Name8", 2:"Name9"})
        test(blocked["victim"] is None and all(blocked[k]["matches"] for k in READS) and
             all(blocked["ranking"][k] == blocked["ranking"]["Link"] for k in ARMS) and
             (2 in blocked["protected"]) == (n==2), ("saturation",n))
    short = sample({1:"Name5", 5:"Name4"}, n=5)
    test(short["pool"] == [4] and short["Follow"]["matches"] == [4] and
         short["Follow"]["pick"] is None, "no alternate destination")
    blank = sample({1:"Name5", 5:"Name7"}, titled=False)
    test(not blank["eligible"] and all(r == [1,2,3,4] for r in blank["ranking"].values()),
         "title-free fallback")
    same = sample({1:"Name5", 5:"Name1 Name4"},titles={2:"Name1 (town)"})
    test(2 not in same["eligible"] and same["ranking"]["Follow"] == [1,5,2,4] and
         same["Follow"]["rank"] == same["Follow"]["pick"] == 4,
         "same title addresses and restored displaced record")
    result = question["ranking"]
    def score(support,arm):
        q = Query("Where?",12,support,None,"synthetic")
        return metrics.score(q,result[arm],{})["all"]
    for gold in ((1,5,7),(1,5,2,7)):
        test(score(gold,"Follow") and all(not score(gold,k) for k in
             ("Parallel","Link","FollowShift","FollowRank")), ("support scoring",len(gold)))
    test(not score((5,2,7,8),"Follow") and score((5,2,7),"Follow"),"wrong anchor capacity")
    return len(checks)


def fixtures():
    rng = random.Random(645)
    count = 0
    for _ in range(128):
        names = [f"Place{n}" for n in rng.sample(range(10000),17)]
        order = list(range(1,18))
        rng.shuffle(order)
        for reverse in (False,True):
            physical = [18-i for i in order] if reverse else order
            paired(names, physical, reverse)
            count += 1
    return dict(follow=count,parallel=count,bridge=count,shift=3*count,gates=edge_cases())


class TestExpansion(unittest.TestCase):
    def test_switches(self):
        self.assertEqual(fixtures(),dict(follow=256,parallel=256,bridge=256,shift=768,gates=12))


    def test_schedule(self):
        import numpy as np
        from .expand_rank import rank, summary

        class Bank:
            def get(self, text, query=False):
                key = 0 if query else int(text.partition("\n")[0][4:])
                vec = np.zeros((2 if key==7 else 1,768), dtype=np.float32)
                vec[:,0] = 1. if query else 1./key
                return vec

        # An extra window for the target must cost a dot without creating a new address.
        pointers = {1:"Name5", 2:"Name8 is here", 5:"Name7"}
        records = [f"Name{i}\n{pointers.get(i,'other')}" for i in range(1,13)]
        trials = [rank(Bank(),"Where?",records,b) for b in (False,True)]
        self.assertEqual(trials[0][0],trials[1][0])
        self.assertEqual(trials[0][2],trials[1][2])
        result = summary([t[2] for t in trials],[t[1] for t in trials])
        for arm in READS:
            self.assertEqual([result[arm][k] for k in ("windows","addresses","checks",
                              "question_checks","anchor_checks","second_checks","trigger")],
                             [26,24,22,22,22,22,2])
        self.assertEqual(result["Follow"]["second_tokens"],2)
        self.assertEqual(result["Parallel"]["second_tokens"],6)
        self.assertEqual(trials[0][0]["ranking"]["Follow"],[1,5,2,7])
        self.assertEqual(trials[0][0]["ranking"]["Parallel"],[1,5,2,8])


if __name__ == "__main__":
    unittest.main()
