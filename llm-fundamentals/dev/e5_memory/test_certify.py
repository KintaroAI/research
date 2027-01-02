"""F647. CPU-only, synthetic signed comparisons and end-to-end near selection."""
from decimal import Decimal
import json
import unittest

import torch

from .audit import require
from .canonical import Vocabulary
from .certify import certify, search


def _bank(rows):
    raw = torch.tensor(rows, dtype=torch.bfloat16)
    return Vocabulary.from_bank(torch.arange(len(raw)),raw), raw


def _case(rows, query=(1.,0.)):
    v, raw = _bank(rows)
    x = torch.tensor(query, dtype=torch.float32)
    ids, scores, near, report = search(v,raw,x)
    require(all(torch.equal(a,b) for a,b in zip(v.search(x),(ids,scores,near))), "changed F644 result")
    require(report["flagged"] == report["slots"] == 1 and report["extra_scores"] == len(v.ids),
            "flag coverage")
    case, = report["cases"]
    require(Decimal(case["gap"]) > 0 and report["exact_scores"] == len(case["ids"]), "exact result")
    json.dumps(report,allow_nan=False)
    return case


def _reject(call, reason):
    try:
        call()
    except ValueError as error:
        require(reason in str(error), ("unexpected rejection", str(error)))
        return
    raise ValueError("accepted " + reason)


def fixtures():
    # Three near leaders, one wider safety candidate, one well-separated class.
    many = [[1,0],[1,2.**-20],[1,-2.**-21],[1,2.**-17],[0,1]]
    case = _case(many,(1.,2.**-24))
    require(case["near"] == 2 and case["ids"] == [0,1,2,3] and
            (case["winner"],case["exact_runner"]) == (0,2), "incomplete candidate band")

    # Raw dot products alone would misorder the two negative candidates.
    s = 2.**-46
    for rows, expected in (([[0,1],[s,1],[-s,1]], (1,0)),
                           ([[-s,1],[0,1],[-2*s,1]], (1,0)),
                           ([[-s,1],[-2*s,4],[-s,2**-1]], (1,0))):
        case = _case(rows)
        require((case["winner"],case["exact_runner"]) == expected, "signed ranking")

    # Rounded tie, unique exact winner. The query equals neither input.
    close = [[1,0],[1,2.**-36]]
    query = (1.,2.**-39)
    case = _case(close,query)
    require(case["winner"] == 0 and case["fp64_gap"] == 0 and
            Decimal(case["gap"]) < Decimal("1e-21"), "rounded tie")
    _reject(lambda:_case(close[::-1],query), "exact winner disagrees")
    _reject(lambda:_case([[1,0],[2,0]]), "exact cosine tie")
    for bad in ((0.,0.), (float("nan"),1.)):
        _reject(lambda:_case(close,bad), "invalid cosine vector")

    aliases = _case([[1,0],[1,2.**-20],[1,0]])
    require(aliases["ids"] == [0,1] and aliases["winner"] == 0, "alias entered comparison twice")
    return dict(multiple=1, signs=3, near=1, invalid=2, aliases=1, tie=1, disagreement=1)


class Certify(unittest.TestCase):
    def test_fixtures(self):
        self.assertEqual(fixtures(), dict(multiple=1, signs=3, near=1, invalid=2,
                                          aliases=1, tie=1, disagreement=1))

    def test_second_layout(self):
        v, raw = _bank([[1,0],[1,2.**-17],[0,1],[2.**-20,1]])
        x = torch.tensor([[[1.,0.],[0.,1.]], [[0.,1.],[1.,0.]]])
        first = v.search(x)
        force = torch.tensor([[True,True],[False,False]])
        report = certify(v,raw,x,*first,force=force)
        self.assertEqual(report["slots"],4)
        self.assertEqual(report["flagged"],3)
        self.assertEqual(report["exact_scores"],6)
        self.assertEqual(report["extra_scores"],12)
        self.assertEqual([r["index"] for r in report["cases"]],[0,1,2])
        self.assertEqual([r["near"] for r in report["cases"]],[0,1,1])
        with self.assertRaises(ValueError):
            certify(v,raw,x,*first,force=force.flatten())

    def test_invalid_flag(self):
        v, raw = _bank([[1,0],[1,2.**-18]])
        query = raw[:1]
        ids, scores, near, report = search(v,raw,query)
        self.assertEqual(report["cases"],[])
        self.assertEqual(report["extra_scores"],0)
        with self.assertRaises(ValueError):
            certify(v,raw,query,ids,scores,near+1)
        with self.assertRaises(ValueError):
            certify(v,raw,query*0,ids,scores,near)

    def test_lower_tie(self):
        case = _case([[1,2.**-20],[1,-2.**-20],[1,0]])
        self.assertEqual((case["winner"],case["exact_runner"]),(2,0))
        _reject(lambda:_case([[1,2.**-20],[1,-2.**-20]]), "exact cosine tie")


if __name__ == "__main__":
    unittest.main()
