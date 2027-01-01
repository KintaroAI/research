from unittest import TestCase

from continuous import Hit
from memory_display_text import fields,render
from memory_policy import response_prompt


class DisplayTest(TestCase):
    def test_orders(self):
        h = Hit(("example","transfer","yellow","1"),2,"ok",("Bob","Alice"),(2,),1)
        texts = [render("Q",[h],s) for s in ("sentence","labels","reverse","swapped")]
        self.assertEqual(texts[0],response_prompt("Q",[h]))
        self.assertNotEqual(texts[1],texts[2])
        self.assertEqual(fields(texts[1]),fields(texts[2]))
        self.assertEqual(fields(texts[3])["1","after"],"Bob")
        with self.assertRaises(ValueError):
            fields(texts[1]+"\n"+texts[2])

    def test_ambiguous(self):
        h = Hit(("example","transfer","yellow","1"),2,"conflict",(),(1,2),2)
        self.assertEqual(fields(render("Q",[h])),{})
        self.assertEqual(render("Q",[h]),response_prompt("Q",[h]))
