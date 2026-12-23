"""Research dependencies are isolated from the deployed site."""
import unittest
import pandas as pd

from challenger import assess, picks
from quinte.history import prior


class Experiment(unittest.TestCase):
    def test_exact_is_subset(self):
        actual = [5,4,3,2,1]
        self.assertEqual(assess(actual, actual)["exact"],1)
        self.assertEqual(assess(actual, actual[::-1]),dict(hits=5, anyOrder=1, exact=0, winner=0))
        self.assertEqual(assess(actual,[1,2,3,4,6])["anyOrder"],0)
        with self.assertRaises(ValueError):
            assess(actual,[1,1,1,1,1])

    def test_order_only_reorders_selected(self):
        d = pd.DataFrame(dict(number=[1,2,3,4,5,6],a=[1,1,1,1,1,1], b=[1,2,3,4,5,6]))
        self.assertEqual(picks(d,"a","b"),[5,4,3,2,1])

    def test_no_current_day_information(self):
        d = pd.DataFrame(dict(day=[1,1,2,2,3,3], trainer=["a","a","a","b","a","b"]))
        v = pd.DataFrame(dict(wins=[1,0,1,1,0,0]))
        h = prior(d,["trainer"],v)
        self.assertEqual(h.wins.tolist(), [0,0,1,0,2,1])
        v.loc[2:,"wins"] = 0
        pd.testing.assert_frame_equal(h.iloc[:4],prior(d,["trainer"],v).iloc[:4])
