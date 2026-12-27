"""Small constructed cases. Never read the C33 cohorts or output files."""
import itertools
import unittest

from frozen_tiles import (call, compete, decode, direct, distance, execute, fit,
                          neighbors, transform)


class TestTiles(unittest.TestCase):
    def test_two_link_types(self):
        source = ["0" * i + "2" + "0" * (35 - i) for i in range(36)]
        copy = fit([(x, x[::-1]) for x in source])
        detect = fit([(x, x.replace("2", "1")) for x in source])
        self.assertEqual(copy, list(reversed(range(36))))
        self.assertEqual(detect, list(range(36, 72)))
        tile = "10" * 17 + "02"
        self.assertEqual(call(copy, tile), tile[::-1])
        self.assertEqual(call(detect, tile), "0" * 35 + "1")

    def test_geometry(self):
        tile = "02" + "0" * 34
        buttons = list(reversed(range(36)))
        for path, end in (("A", 11), ("B", 4), ("AB", 6), ("BA", 29),
                          ("AA", 34), ("ABA", 4), ("AAB", 31)):
            self.assertEqual(transform(tile, path, buttons).index("2"), end)
            self.assertEqual(transform(tile, path + "C", buttons).index("1"), 35 - end)

    def test_vote_and_freeze(self):
        t = "2" + "0" * 35
        identity = list(range(36))
        skills = dict(A=identity, B=identity[::-1], C=list(range(36, 72)))
        before = repr(skills)
        votes = compete(skills, [("xz", t, "1" + "0" * 35)] * 2,
                        ["BAC", "ABC"], decode)
        self.assertEqual(votes, [0, 1])
        blocks = decode("wz", "ABC", "AB")
        self.assertEqual(blocks, ["AB", "C"])
        self.assertEqual(execute(skills, "".join(blocks), t)[-1], "0" * 35 + "1")
        self.assertEqual(before, repr(skills))

    def test_neighbors(self):
        table = {"xz": list(range(36)), "yz": list(reversed(range(36)))}
        t = "2" + "0" * 35
        self.assertEqual(distance("xyz", "yxz"), 2)
        self.assertEqual(neighbors(table, "yz", 2), ["yz", "xz"])
        self.assertEqual(direct(table, "yz", ["yz", "xz"], t), t[::-1])
        for p in itertools.permutations("xyz"):
            self.assertEqual(distance(p, "xyz"), distance("xyz", p))


if __name__ == "__main__":
    unittest.main()
