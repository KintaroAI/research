"""CPU tests including the independent English parser."""
import itertools
import unittest

import memory_boxes as boxes
from memory_audit import verify_scene
from memory_metrics import fixtures, delta, scores


class Boxes(unittest.TestCase):
    def test_holdout(self):
        for words in (boxes.OBJECTS, boxes.PEOPLE):
            pairs = [set(boxes.partition(words, s)) for s in ("train", "pilot", "test")]
            self.assertEqual(sum(map(len, pairs)), len(set.union(*pairs)))
            self.assertEqual(len(set.union(*pairs)), len(list(itertools.combinations(words, 2))))
            self.assertEqual(set(sum(map(list, pairs[0]), [])), set(words))

    def test_exchange(self):
        for wording in boxes.WORDINGS:
            rows = list(boxes.rows("pilot", wording))
            for i in range(0,len(rows),8):
                verify_scene(rows[i:i+8])
            self.assertEqual(fixtures(rows), 5)
            self.assertEqual(delta(rows, "yes", "no"), [1.0]*3)
            self.assertEqual(scores(rows, "yes")["quarters"], 64)
            rows[3]["gold"] ^= 1
            with self.assertRaises(ValueError):
                verify_scene(rows[:8])

    def test_erasure(self):
        for wording in boxes.WORDINGS:
            rows = list(boxes.rows("pilot", wording))
            for r in rows:
                for arm in ("full", "compact", "erase_a", "erase_b"):
                    p = boxes.prompt(r, True, arm)
                    self.assertEqual(p, boxes.prompt(dict(r, gold=1-r["gold"]), True, arm))
                    if arm.startswith("erase"):
                        self.assertEqual(p, boxes.prompt(rows[rows.index(r)^(2 if arm=="erase_a" else 1)],
                                                        True, arm))


if __name__ == "__main__":
    unittest.main()
