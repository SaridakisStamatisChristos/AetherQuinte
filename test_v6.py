import json
from datetime import datetime, timedelta
from pathlib import Path
import unittest
import pandas as pd
import numpy as np
from quinte.feed import PARIS
from quinte.selectivity import decide, describe
from forward_v6 import update
from selectivity import calibrate


class SelectivityTests(unittest.TestCase):
    def setUp(self):
        self.gate=json.loads(Path("benchmarks/v6-model.json").read_text())

    def test_freeze(self):
        with self.assertRaises(ValueError):
            calibrate(pd.DataFrame({"year":[2023]}))
        d=pd.read_csv("benchmarks/v6-decisions.csv")
        self.assertEqual(len(d),1187)
        self.assertEqual(d.key.nunique(),1187)
        self.assertTrue((d.selected==(d.score>=self.gate["cutoff"])).all())

    def test_permutation(self):
        x=np.random.default_rng(42).random((16,12))
        a,i=describe(x,"PLAT",self.gate["form"])
        b,j=describe(x[::-1],"PLAT",self.gate["form"])
        np.testing.assert_allclose(a,b)
        np.testing.assert_array_equal(i,15-j)
        self.assertEqual(decide(a,self.gate)[1],decide(b,self.gate)[1])

    def test_financial_reconciliation(self):
        data=pd.read_csv("benchmarks/v6-results.csv")
        original=pd.read_csv("benchmarks/payouts.csv")
        self.assertEqual(len(data),96)
        for (engine,k),g in data.groupby(["engine","picks"]):
            money=["cost_eur","gross_eur","net_eur"]
            all_row=g[g.subset=="all"].iloc[0]
            prev=original[(original.engine==engine)&(original.picks==k)].iloc[0]
            for c in money:
                self.assertAlmostEqual(all_row[c],prev[c],places=2)
                self.assertAlmostEqual(all_row[c],g[g.subset!="all"][c].sum(),places=2)

    def test_no_backfill_or_overwrite(self):
        now=datetime(2026,12,23,11,tzinfo=PARIS)
        race=dict(numOrdre=1,discipline="PLAT",distance=1200,statut="PROGRAMMEE",
                  categorieStatut="A_PARTIR",heureDepart=int(now.timestamp()+3600)*1000,
                  paris=[dict(typePari="QUINTE_PLUS")],nombreDeclaresPartants=12)
        def get(url):
            if url.endswith("/participants"):
                return dict(participants=[dict(numPmu=n,statut="PARTANT") for n in range(1,13)])
            return dict(programme=dict(reunions=[dict(numOfficiel=1,
                        hippodrome=dict(libelleCourt="TEST"),courses=[race])]))
        old=update({},self.gate,lambda:now,get)
        later=now+timedelta(hours=2)
        race.update(arriveeDefinitive=True,ordreArrivee=[[1],[2],[3],[4],[5]])
        self.assertEqual(update({},self.gate,lambda:later,get),{})
        record=next(iter(update(old,self.gate,lambda:later,get).values()))
        self.assertEqual(record["captured"],now.isoformat())
        self.assertEqual(record["hits"],5)
