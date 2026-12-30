"""Only the measured F309 overlap should count as an expected negative."""
import unittest

from recheck import REJECTION,expected_rejection


class Rejection(unittest.TestCase):
    def test_guard(self):
        training = {'F257':{'hits':list(range(25))},'other':{'hits':[]}}
        result = dict(training=training,decision='negative')
        error = REJECTION+repr(training)
        self.assertTrue(expected_rejection('setup passed\n'+error+'\nmake error',result))
        for text in ['file missing',error+'\n'+error,REJECTION+'bad syntax',
                     REJECTION+repr({'F257':{'hits':list(range(25))}})]:
            self.assertFalse(expected_rejection(text,result))
        self.assertFalse(expected_rejection(error,dict(result,decision='success')))
        training['F257']['hits'].pop()
        self.assertFalse(expected_rejection(REJECTION+repr(training),result))


if __name__=='__main__':
    unittest.main()
