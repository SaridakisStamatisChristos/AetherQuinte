import unittest
from itertools import permutations
import numpy as np
from joint import decode, log_probability, fit_stages
import pandas as pd


class JointTests(unittest.TestCase):
    def test_brute_force(self):
        a = np.random.default_rng(42).normal(size=(7,5))
        choices = list(permutations(range(7),5))
        probabilities = np.array([np.exp(log_probability(a,o)) for o in choices])
        self.assertAlmostEqual(probabilities.sum(),1.)
        order, best = decode(a)
        self.assertEqual(order,list(choices[probabilities.argmax()]))
        self.assertAlmostEqual(np.exp(best),probabilities.max())
        fixed = [1,3,4,5,6]
        order, best = decode(a,fixed)
        self.assertEqual(set(order),set(fixed))
        self.assertAlmostEqual(best,max(log_probability(a,o) for o in permutations(fixed)))

    def test_tied_and_extreme(self):
        order, value = decode(np.zeros((16,5)))
        self.assertEqual(order,[0,1,2,3,4])
        self.assertAlmostEqual(value,-np.log(524160))
        a=np.tile(np.arange(6)[:,None]*1000.,(1,5))
        self.assertEqual(decode(a)[0],[5,4,3,2,1])

    def test_invalid(self):
        for a in [np.ones((4,5)), np.ones((5,4)), np.full((6,5),np.nan)]:
            with self.assertRaises(ValueError):
                decode(a)
        with self.assertRaises(ValueError):
            decode(np.zeros((6,5)),[1,1,2,3,4])

    def test_likelihood(self):
        d=pd.DataFrame(dict(key=np.repeat(np.arange(30),6), ranked=np.tile([1,2,3,4,5,0],30)))
        x=np.tile(np.arange(6.),30)[:,None]
        b=fit_stages(d,x)
        self.assertTrue((b<0).all())
        d.loc[0,"ranked"]=2
        with self.assertRaises(ValueError):
            fit_stages(d,x)
