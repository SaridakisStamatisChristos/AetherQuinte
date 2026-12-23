import unittest
from itertools import combinations, permutations
import numpy as np
from scipy.optimize import check_grad
from scipy.special import softmax

import set_model as sm
from joint import log_probability
from v5 import fit_sets, forecast
import pandas as pd


class SetTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(42)
        self.card=(rng.normal(size=(8,9)),rng.normal(size=(8,4)),np.array([1,1,2,2,4,5,-1,-1]),True)
        self.beta=rng.normal(size=len(sm.NAMES))
        self.stages=rng.normal(size=(5,9))

    def test_brute(self):
        raw,ctx,trainers,trot=self.card
        z=np.column_stack([raw[:,0],ctx])
        z=(z-z.mean(axis=0))/z.std(axis=0).clip(min=.05)
        fields=list(combinations(range(8),5))
        scores=[]
        for group in fields:
            pairs=list(combinations(group,2))
            same=sum(trainers[i]>=0 and trainers[i]==trainers[j] for i,j in pairs)
            effects=sum(z[i]*z[j] for i,j in pairs)/2
            row=np.r_[raw[list(group)].sum(axis=0),effects,same,same*.5,effects[0]*.5]
            scores.append(row@self.beta)
        order,prob=sm.predict(self.card,self.beta,self.stages)
        best=fields[np.argmax(scores)]
        self.assertEqual(sorted(order),list(best))
        self.assertAlmostEqual(prob,max(softmax(scores)),places=5)
        logits=raw@self.stages.T
        self.assertAlmostEqual(log_probability(logits,order),
                               max(log_probability(logits,p) for p in permutations(best)))

    def test_gradient(self):
        x=sm.features(*self.card).astype(float)
        starts=np.array([0,20])
        y=x[2]+x[30]
        def objective(b):
            return sm.loss(b,x,starts,y,2.)
        error=check_grad(lambda b:objective(b)[0],lambda b:objective(b)[1],self.beta)
        self.assertLess(error,1e-4)

    def test_uniform(self):
        order,p=sm.predict(self.card,np.zeros_like(self.beta),self.stages)
        self.assertEqual(len(set(order)),5)
        self.assertAlmostEqual(p,1/56)

    def test_permutation(self):
        order,p=sm.predict(self.card,self.beta,self.stages)
        ix=np.array([4,7,3,1,0,2,5,6])
        other=tuple(a[ix] for a in self.card[:3])+(True,)
        second,q=sm.predict(other,self.beta,self.stages)
        self.assertEqual(order,ix[second].tolist())
        self.assertAlmostEqual(p,q,places=5)

    def test_boundaries(self):
        with self.assertRaises(ValueError):
            fit_sets(pd.DataFrame({"year":[2023]}),None,None)
        with self.assertRaises(ValueError):
            forecast(pd.DataFrame({"ranked":[1]}),None,None,None,None)
        with self.assertRaises(ValueError):
            sm.sets(5)
