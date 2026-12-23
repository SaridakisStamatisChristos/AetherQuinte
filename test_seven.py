import unittest
from itertools import combinations, permutations
import numpy as np
from seven import extend, stage_mass, metrics
from joint import log_probability


class SevenTests(unittest.TestCase):
    def test_exact_mass(self):
        z=np.random.default_rng(42).normal(size=(7,5))
        explicit=[sum(np.exp(log_probability(z,p)) for p in permutations(s))
                  for s in combinations(range(7),5)]
        np.testing.assert_allclose(stage_mass(z),explicit)

    def test_pair(self):
        nums=np.arange(1,12)
        five=[7,3,11,8,2]
        prob=np.random.default_rng(13).dirichlet(np.ones(462))
        pick=extend(nums,five,prob)
        def coverage(extra):
            return sum(p for s,p in zip(combinations(nums,5),prob)
                       if set(s)<=set(five).union(extra))
        self.assertEqual(pick[:5],five)
        self.assertAlmostEqual(coverage(pick[5:]),max(coverage(pair)
                               for pair in combinations(set(nums)-set(five),2)))

    def test_order(self):
        m=metrics([1,2,3,4,5],[1,6,2,3,7,4,5])
        self.assertEqual((m["allFive"],m["relative"],m["exact"]),(1,1,0))
        with self.assertRaises(ValueError):
            metrics([1,2,3,4,5],[1,2,3,4,5,6,6])
