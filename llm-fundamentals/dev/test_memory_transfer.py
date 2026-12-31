import unittest

import memory_boxes as boxes
import memory_transfer as t
from memory_audit import verify_scene


class Invariance(unittest.TestCase):
    def test_hold_roles(self):
        for r in boxes.rows("pilot","inverse"):
            a,b = t.render(r,"base")
            for change in t.CHANGES[1:]:
                left,right = t.render(r,change)
                self.assertEqual(left!=a,"a" in change.split("_")[-1])
                self.assertEqual(right!=b,"b" in change.split("_")[-1])
                self.assertEqual((left,right),t.render(dict(r,q=1-r["q"],gold=1-r["gold"]),change))
            self.assertNotIn(r["query"],t.reverse(r["names"][r["q"]],False).split())
            self.assertIn(r["names"][r["q"]],t.suffix(r,"reverse",True))

    def test_reverse(self):
        rows=list(boxes.rows("pilot","inverse"))
        for i in range(0,len(rows),8):
            verify_scene(rows[i:i+8])
        for r in rows:
            item = r["objects"][r["gold"]]
            color = r["colors"][r["b"]^r["q"]]
            self.assertIn("The "+item+" is in the "+color+" box.",r["left"])
            self.assertIn("The "+color+" box is with "+r["names"][r["q"]]+".",r["right"])


if __name__=="__main__":
    unittest.main()
