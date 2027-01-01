import unittest

from continuous import Journal
from handover_stream import observe
from memory_policy import Browsing, Request, choose, caption, response_prompt


class TestBrowsing(unittest.TestCase):
    def setUp(self):
        self.j = Journal()
        observe(self.j,"a","Bob received the red box from Ted.",step=1)
        observe(self.j,"a","Bob gave the red box to Max.",step=2)
        observe(self.j,"a","Ted is in Berlin.")
        observe(self.j,"a","The red box has contained the ring throughout.")
        self.q = Request("a","ring","Where is the original owner?",4)
        observe(self.j,"a","Ted is in Paris.")

    def test_menu(self):
        b = Browsing(self.j,self.q)
        self.assertNotIn("Ted", b.menu(0)[1])
        self.assertNotIn("Bob", b.menu(0)[1])
        b.take("transfer 1")
        with self.assertRaises(ValueError):
            b.take("visit Max")
        self.assertIn("Ted", b.menu(0)[1])
        b.take("visit Ted")
        self.assertEqual(b.options(), [])
        with self.assertRaises(ValueError):
            b.take("transfer 2")
        self.assertIn("Berlin",response_prompt(self.q.question,b.hits))
        self.assertNotIn("Paris",response_prompt(self.q.question,b.hits))

    def test_mask(self):
        b = Browsing(self.j,self.q,hide_second=True)
        b.take("transfer 2")
        self.assertIn("missing",caption(b.hits[-1]))
        self.assertNotIn("Max",b.menu(2)[1])
        self.assertGreater(b.hits[-1].visits,0)

    def test_choose(self):
        self.assertEqual(choose(["c","a","b"],[3,4,2]),"a")
        self.assertIsNone(choose(["c","a","b"],[3,4,4]))
        with self.assertRaises(ValueError):
            choose(["a","a"],[1,0])
