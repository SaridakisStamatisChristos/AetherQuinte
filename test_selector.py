import json
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

from selector import FEATURES, choose, predict, learn


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.model = json.loads(Path("benchmarks/selector-weights.json").read_text())
        self.x = np.asarray(self.model["mean"])
        self.a, self.b = list(range(5)), list(range(5,10))

    def test_decision_is_whole_list(self):
        for advantage in [-1,0,1]:
            self.model["intercept"] = advantage
            source, result = choose(self.a,self.b,self.x,self.model)
            self.assertEqual(source, "v3" if advantage>0 else "v2")
            self.assertIs(result,self.b if advantage>0 else self.a)
        self.assertEqual(choose(self.a,self.a,self.x,self.model),("v2",self.a))

    def test_boundary(self):
        with self.assertRaises(ValueError):
            learn(pd.DataFrame({"year":[2023]}),np.ones((1,9)))
        with self.assertRaises(ValueError):
            predict(pd.DataFrame({"ranked":[1]}),np.ones((1,9)),None,self.model)
        with self.assertRaises(ValueError):
            choose(self.a,self.b,np.full(len(FEATURES),np.nan),self.model)

    def test_one_decision_per_race(self):
        data = pd.DataFrame(dict(key=np.repeat(["a","b"],10),discipline="PLAT",
                                 number=np.tile(np.arange(1,11),2)))
        rng=np.random.default_rng(42)
        records=predict(data,rng.normal(size=(20,9)),rng.normal(size=(5,9)),self.model)
        self.assertEqual(set(records),{"a","b"})
        for d in records.values():
            self.assertEqual(d["selector"],d[d["source"]])
            self.assertEqual(len(set(d["selector"])),5)
