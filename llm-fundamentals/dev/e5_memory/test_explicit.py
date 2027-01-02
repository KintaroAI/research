import unittest

from .bridge_path import second_turn
from .explicit import literal


class Binding(unittest.TestCase):
    def test_controls(self):
        body = "John visited London.\nTim visited Berlin.\nWho did what?"
        first,q = literal(body,"John")
        second,p = literal(body,"user")
        self.assertEqual(first.replace(q,p),second)
        self.assertEqual(q,"Which city did John visit? Reply with just the city name.")
        self.assertIn("did user visit",p)
        self.assertEqual(first.replace("did John visit","did that person visit"),
                         second_turn(dict(suffix=body)))
        self.assertEqual(literal(body+" Unavailable answer", "John"),(first,q))
