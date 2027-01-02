"""F659 synthetic admission fixtures. Never use campaign labels to define a return."""
import random
import unittest

import numpy as np
from memory_eval import metrics
from memory_eval.schema import Query

from .audit import require
from .expand import select as locked
from .expand_rank import rank as old_rank
from .links import prepare
from .slots import OLD, READS, select
from .slots_rank import panels, pools, previous, rank


def paired(names,order,reverse):
    a,b,c,d,e,f,g,h,i = order[:9]

    def trial(duplicate=False,swap=False):
        text = [None]*len(order)
        second,other = (8,7) if swap else (7,8)
        for j,address in enumerate(order):
            name = names[0].upper()+" (place)" if duplicate and j==2 else names[j]
            body = {0:names[4] if duplicate else names[4]+" "+names[5],
                    1:names[other],4:names[second]}.get(j,"no clue")
            text[address-1] = name+"\n"+body
        docs = prepare(text)
        row = select(docs,"which city",order,reverse)[0]
        ref = locked(docs,"which city",order,reverse)[0]
        require(all(row[k]==v for k,v in ref.items() if k!="ranking") and
                {k:row["ranking"][k] for k in OLD}==ref["ranking"],"locked path")
        require(row==select(docs,"which city",order,not reverse)[0],"changed timing order")
        return row

    first = trial()
    r = first["ranking"]
    require(r["Link"]==r["Follow"]==r["Parallel"]==[a,e,f,b] and
            first["victim"] is None and first["drop"]==b and first["credit"]==[e,f]
            and first["other"]==e,"saturated release")
    for arm,pick in (("Follow",h),("Parallel",i)):
        key = "Free"+arm
        offer = first["offers"][arm]
        pool = first["pool"]
        shift = pool[(pool.index(pick)+len(pool)//2)%len(pool)]
        require(r[key]==[a,e,f,pick] and r[key+"Rotate"]==[a,pick,f,b] and
                r[key+"Rank"]==[a,e,f,c] and r[key+"Shift"]==[a,e,f,shift] and
                offer==dict(pick=pick,shift=shift,rank=c) and shift!=pick,"matched controls")
    changed = trial(swap=True)
    require(changed["ranking"]["FreeFollow"]==r["FreeParallel"] and
            changed["ranking"]["FreeParallel"]==r["FreeFollow"] and
            changed["drop"]==b and changed["other"]==e,"unresponsive or leaking cue")
    second = trial(duplicate=True)
    rank4 = second["ranking"]
    require(second["credit"]==[e,c] and second["victim"]==c and second["drop"]==b and
            rank4["Link"]==[a,e,b,c] and rank4["Follow"]==[a,e,b,h] and
            rank4["FreeFollow"]==[a,e,h,c],"duplicate identity or credit")
    q = Query("which city",len(order),(a,e,c,h),None,"fixture")
    require(metrics.score(q,rank4["FreeFollow"],{})["all"]==1 and
            metrics.score(q,rank4["Follow"],{})["all"]==0,"sibling is a distinct address")


def boundaries():
    def trial(bodies,n=12,titled=True,q="where"):
        records = [f"Name{i}\n{bodies.get(i,'none')}" for i in range(1,n+1)]
        return select(prepare(records,titled),q,list(range(1,n+1)))[0]

    empty = trial({1:"Name6",2:"Name8"},titled=False)
    require(empty["credit"]==[] and all(v==[1,2,3,4] for v in empty["ranking"].values()),
            "empty titles")
    small = trial({1:"Name5",5:"Name4"},n=5)
    require(small["pool"]==[4] and small["Follow"]["matches"]==[4] and
            small["offers"]["Follow"]["pick"] is None,"no alternative")
    fallback = trial({2:"Name7"})
    require(fallback["entrant"] is None and fallback["ranking"]["FreeParallel"]==
            fallback["ranking"]["FreeFollow"]==[1,2,3,7],"no new source")
    all_credited = trial({1:"Name5",5:"Name6"},q="Name2 and Name3")
    require(all_credited["credit"]==[5,2,3] and all_credited["drop"]==5 and
            all_credited["ranking"]["FreeFollow"]==[1,6,2,3],"E5 tie priority")
    wrong = Query("where",12,(2,3,5,6),None,"fixture")
    require(all(not metrics.score(wrong,v,{})["all"] for v in all_credited["ranking"].values()),
            "wrong anchor consumes a slot")
    repeat = trial({1:"Name5",5:"Name1 Name5 Name9 Name11x"},q="Where is Name9?")
    require(repeat["Follow"]["matches"]==[] and
            repeat["ranking"]["FreeFollow"]==repeat["ranking"]["Link"],"repeated mention")
    return 6


def mapping():
    shared = "Title\nA first passage"
    rows = [(str(i),"query "+str(i),(shared,shared,"Title\nAnother passage",f"Title\nCase {i}"))
            for i in range(17)]
    manifest = pools(rows)
    replacement = pools([("alias"+c,"other",docs) for c,_,docs in rows])
    require(manifest["blocks"]==replacement["blocks"] and all(x["addresses"]==y["addresses"]
            for x,y in zip(manifest["maps"],replacement["maps"],strict=True)),"metadata leak")
    combined = dict(panels(rows,manifest))["pooled"]
    for block in manifest["blocks"]:
        ids = block["cases"]
        maps = [manifest["maps"][i]["addresses"] for i in ids]
        require(len(block["sources"])==len(ids)+3 and all(len(set(t))==4 for t in maps)
                and len({tuple(t[:3]) for t in maps})==1 and len({t[-1] for t in maps})==len(ids)
                and all(combined[i][2]==combined[ids[0]][2] for i in ids),"dedup or mapping")
    return 1


def fixtures():
    randomizer = random.Random(659)
    n = 0
    for _ in range(128):
        names = ["Place"+str(v) for v in randomizer.sample(range(100000),17)]
        order = randomizer.sample(range(1,18),17)
        for reverse in (False,True):
            paired(names,[18-j for j in order] if reverse else order,reverse)
            n += 1
    return dict(release=n,rotate=n,duplicate=n,source=n,mapping=mapping(),boundaries=boundaries())


class Slots(unittest.TestCase):
    def test_evidence(self):
        self.assertEqual(fixtures(),dict(release=256,rotate=256,duplicate=256,source=256,
                                         mapping=1,boundaries=6))

    def test_work(self):
        class Bank:
            def get(self,text,query=False):
                i = 0 if query else int(text.partition("\n")[0][4:])
                v = np.zeros((2 if i==5 else 1,768),np.float32)
                v[:,0] = 1 if query else 1/i
                return v

        body = {1:"Name5 Name6",2:"Name9",5:"Name8"}
        records = [f"Name{i}\n{body.get(i,'neutral')}" for i in range(1,13)]
        row,_,bill = rank(Bank(),"place",records)
        before,_,charge = old_rank(Bank(),"place",records)
        previous(dict(row,case="sample"),bill,dict(before,case="sample"),charge)
        for a in READS:
            self.assertEqual([bill[a][k] for k in ("addresses","windows","anchor_reads",
                             "second_reads","trigger","free_trigger")],[12,13,1,1,0,1])
            self.assertEqual([bill[a][k] for k in ("question_checks","anchor_checks",
                             "second_checks")],[11]*3)
        self.assertEqual(row["ranking"]["FreeFollow"],[1,5,6,8])
        self.assertEqual(row["ranking"]["FreeParallel"],[1,5,6,9])


if __name__=="__main__":
    unittest.main()
