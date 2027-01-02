"""F648. Verify the color intervention and require gains beyond a single pair."""
import unittest

import torch

from .colors import passes, schedule, validate


class Colors(unittest.TestCase):
    def test_stream(self):
        s = schedule()
        self.assertEqual(s[:8,0,0].tolist(),[0,0,4,4,8,8,12,12])
        self.assertEqual(s[0,::4,0].tolist(),[0,32,68,100,136,168,204,236])
        self.assertEqual(s[0,:4,0].tolist(),[0,2,1,3])
        for j in (0,1):
            wrong = s.clone()
            wrong[0,0,j] += 1
            with self.assertRaises(ValueError):
                validate(wrong)

    def test_gains(self):
        def row(wins):
            colors = []
            for j in range(8):
                # Four hits per panel before adding any complete wins.
                ids = [[[1,2],[1,2]] if (i//4,j) in wins else [[1,2],[2,1]] for i in range(32)]
                top = dict(ids=ids,values=[[[1,0],[1,0]]]*32)
                colors.append(dict(top=top,archive=list(range(32)),passed=True,scores={"collapsed_panels":0}))
            return dict(colors=colors)
        y = torch.ones(32,2,dtype=torch.long)
        old = row(set())
        good = row({(0,4),(1,4),(2,4),(2,5)})
        self.assertTrue(passes(old,good,y))
        self.assertFalse(passes(old,row({(0,j) for j in range(4,8)}),y))
        self.assertFalse(passes(old,row({(i,4) for i in range(4)}),y))
        self.assertFalse(passes(row({(4,6)}),good,y))
        good["colors"][0]["passed"] = False
        self.assertFalse(passes(old,good,y))


if __name__=="__main__":
    unittest.main()
