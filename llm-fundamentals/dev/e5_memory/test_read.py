import unittest
import torch

from .read_cases import events,unique,queries,validate
from .read_scores import report
from .read_path import best


def fixtures():
    rows = list(queries("pilot","owner"))
    validate(rows,"pilot","owner")
    for bad in (rows[:-1],rows[:-1]+rows[:1],rows[:-1]+[dict(rows[-1],order=7)]):
        try:
            validate(bad,"pilot","owner")
        except ValueError:
            continue
        raise RuntimeError("accepted bad panel")
    if best(torch.tensor([[2.,2.],[3.,2.]]))[-1].tolist()!=[-1,0]:
        raise RuntimeError("ties")
    return 4


class Controls(unittest.TestCase):
    def test_damage(self):
        self.assertEqual(fixtures(),4)

    def test_splits(self):
        for split,n in zip(("train","pilot","test"),(2688,60,384)):
            self.assertEqual(len(unique(events(split))),n)

    def test_grid(self):
        for task in ("owner","city"):
            rows = list(queries("pilot",task))
            validate(rows,"pilot",task)
            for i,r in enumerate(rows):
                k = 4 if task=="owner" else 16
                r["pred"] = dict(Text=r["gold"],ReverseText=rows[i^k]["gold"],Empty=None,
                                 Soft=r["gold"], Fixed=rows[i&~k]["gold"],Unrelated=None,
                                 Nearest=r["gold"],Constant=None)
            self.assertTrue(report(rows,task,True)["passed"])
            for r in rows:
                r["pred"]["Soft"]=r["pred"]["Fixed"]
            self.assertFalse(report(rows,task,True)["passed"])
