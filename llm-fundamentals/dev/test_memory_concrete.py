import unittest

from memory_concrete_text import (
    codebook, OWNERS, WORDS, TARGETS, CONDITIONS, interpret, question, rotate, unanimous)


class TestFiction(unittest.TestCase):
    def test_inverse(self):
        for k,target in enumerate(TARGETS):
            log=[]
            for i,rev in CONDITIONS:
                word=OWNERS[i][k//2][k%2]
                log.append(dict(scores=[int(w==word) for w in WORDS]))
                self.assertEqual(codebook(OWNERS[i])[word],target)
            answers=interpret(log)
            self.assertEqual(unanimous(answers["concrete"]),target)
            self.assertNotEqual(unanimous(answers["damaged"]),target)
            log[3]=dict(scores=[0]*6)
            self.assertIsNone(unanimous(interpret(log)["concrete"]))
            with self.assertRaises(ValueError):
                interpret(log[:3])

    def test_faults(self):
        for value in (OWNERS[0][1:],(OWNERS[0][0],)*3):
            with self.assertRaises(ValueError):
                codebook(value)
        with self.assertRaises(ValueError):
            unanimous([])
        self.assertIsNone(unanimous(["current-name",None]))
        self.assertIsNone(unanimous(["initial-name","middle-name"]))
        self.assertIsNone(rotate(None))

    def test_order(self):
        for i in range(2):
            a,b=(question("Who?", "ball",i,j).splitlines() for j in (False,True))
            self.assertEqual(a[1:4],b[1:4][::-1])
            self.assertEqual(a[:1]+a[4:],b[:1]+b[4:])
            for word in WORDS:
                self.assertNotEqual(codebook(OWNERS[0])[word],codebook(OWNERS[1])[word])
