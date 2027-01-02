import unittest

from .links import choose, prepare, shift, title_key


class Titles(unittest.TestCase):
    def test_unicode(self):
        self.assertEqual(title_key("The ＡＢＢＡ (Movie)"), "the abba")
        self.assertEqual(title_key("the of a"), "")
        self.assertEqual(title_key("New_York"), "new york")

    def test_unique(self):
        records = ["First\nFirst and Olga visited Bursa. A sample Irving.", "Burs\nXYZ",
                   "First (album)\nOlga", "Olga\nIrving", "Bursa\nZ", "Bursa (city)\nBursa",
                   "Irving\nBurs", "Dionne\nD"]
        result = choose(prepare(records), "Does Olga know?", list(range(1,9)))
        self.assertEqual(result["eligible"], [2,4,5,7,8])
        self.assertEqual(result["linked"], [5,7])
        self.assertEqual(result["asked"], [4])
        self.assertEqual(result["ranking"]["Link"], [1,5,7,2])
        self.assertEqual(result["ranking"]["Shift"], [1,7,8,2])
        self.assertEqual(result["ranking"]["Question"], [1,4,2,3])

    def test_controls(self):
        order = [2,3,1,5,6,4]
        self.assertEqual(shift(order, [6,4], [2,1,6,3]), [2,1,4,3])
        self.assertEqual(shift(order, [1], order[:4]), order[:4])
        result = choose(prepare(["no title"]*6), "Who?", order)
        self.assertEqual(list(result["ranking"].values()), [order[:4]]*4)
        self.assertEqual(result["eligible"], [])

    def test_many(self):
        order = list(range(1,10))
        lines = ["Entry\nBob Carl David Ernest"]+[x+"\ncontent" for x in
                 "Harold George Ida Ernest David Carl Bob Jan".split()]
        result = choose(prepare(lines), "Who?", order)
        self.assertEqual(result["ranking"]["Link"], [1,5,6,7])
        self.assertEqual(result["ranking"]["Shift"], [1,7,8,9])
