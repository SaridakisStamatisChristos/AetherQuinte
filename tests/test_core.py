import json
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from quinte.feed import PARIS, programme
from quinte.forecast import forecast, settle
from quinte.features import NAMES, features, matrix, person, results
from quinte.payout import summary, ticket
from quinte.probability import podium
from quinte.update import update

MODEL = json.loads(Path("model.json").read_text())


class Math(unittest.TestCase):
    def test_uniform(self):
        for n in (5, 8, 16):
            np.testing.assert_allclose(podium(np.ones(n)), np.tile([1, 3, 5], (n,1))/n)

    def test_conservation(self):
        w = np.arange(1, 17)
        p = podium(w)
        np.testing.assert_allclose(p.sum(axis=0), [1,3,5])
        np.testing.assert_allclose(p[:,0], w/w.sum())
        np.testing.assert_allclose(p, podium(w[::-1])[::-1])
        self.assertTrue((np.diff(p, axis=1) > 0).all())

    def test_bad_weights(self):
        for weights in ([1]*4, [1]*25, [1]*4+[np.nan], [1]*4+[0]):
            with self.assertRaises(ValueError):
                podium(weights)

    def test_form(self):
        self.assertEqual(features("1p(25)Da", 4, 1, 9, 2, 3, 100),
                         features("1pDa", 4, 1, 9, 2, 3, 100))

    def test_results(self):
        for music, expected in {
            "1a2a3a4a": "1234",            # trot letter is not an arret
            "1A2ADAAA": "12DA",
            "1c2c3hTsAh": "123TA",         # cross letter is not an incident
            "DM212M1M": "D21",             # bare season marker, (21)2m
            "0p3p180p5p": "0305",
            "(25)1m1mDm": "11D",
            "3a(2024)2a": "32",
            "": "", None: "",
            "1p2p3p4p5p6p7p8p9p": "12345678"}.items():
            self.assertEqual("".join(results(music)), expected, music)

    def test_missing_earnings(self):
        rows = [features("1a", 5, 1, 9, 2, 3, e) for e in (100000, None, 300000, None)]
        x = matrix(rows, [0, 0, 0, 1])
        j = NAMES.index("career earnings")
        self.assertAlmostEqual(x[1, j], (x[0, j] + x[2, j]) / 2)
        self.assertEqual(x[3, j], 0)

    def test_person(self):
        self.assertEqual(person("A. Barrier"), person("A.BARRIER"))
        self.assertEqual(person(None), "")

    def test_ticket(self):
        prices = [("Ordre", (4,8,10,5,17), 900.), ("Désordre", (4,8,10,5,17), 40.),
                  ("Bonus 4sur5", (4,8,5,17), 5.), ("Bonus 3", (4,8,10), 4.)]
        for pick, gross in [((4,8,10,5,17), 900), ((8,4,10,5,17), 40), ((4,8,5,17,1), 5),
                            ((10,8,4,1,2), 4), ((1,2,3,5,6), 0)]:
            self.assertEqual(ticket(pick, prices), gross)
        self.assertEqual(summary([0, 0, 6])["roi"], 1)
        self.assertEqual(summary([0, 0, 6])["roiWithoutBest"], -1)


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 23, 12, tzinfo=PARIS)
        self.race = dict(numOrdre=4, discipline="PLAT", distance=1500,
                         heureDepart=int((self.now.timestamp()+600)*1000),
                         paris=[dict(typePari="E_QUINTE_PLUS")],
                         statut="PROGRAMMEE", categorieStatut="A_PARTIR",
                         nombreDeclaresPartants=9)
        self.field = [dict(numPmu=n, statut="PARTANT", musique=f"{n}p",
                           dernierRapportDirect=dict(rapport=n+1,
                           dateRapport=self.now.timestamp()*1000)) for n in range(1,10)]
        self.field[-1]["statut"] = "NON_PARTANT"
        self.card = programme(self.now.date(), self.get)[0]

    def get(self, url):
        if url.endswith("/participants"):
            return dict(participants=self.field)
        return dict(programme=dict(reunions=[dict(numOfficiel=2,
                    hippodrome=dict(libelleCourt="TEST"), courses=[self.race])]))

    def run_model(self):
        return forecast(self.card, self.field, MODEL, self.now)

    def test_automatic(self):
        result = update([], MODEL, lambda:self.now, self.get)
        snapshot = result["history"][0]
        self.assertEqual(snapshot["code"], "R2/C4")
        self.assertTrue(snapshot["blend"])
        self.assertEqual(len(snapshot["rows"]), 8)
        self.assertNotIn("dernierRapportDirect", json.dumps(result))
        self.assertEqual(snapshot["withdrawn"], 1)
        self.race.update(arriveeDefinitive=True, ordreArrivee=[[n] for n in range(1,6)])
        after = self.now + timedelta(hours=1)
        scored = update([snapshot], MODEL, lambda:after, self.get)["history"][0]
        self.assertTrue(scored["evaluation"]["exact"])
        self.assertEqual(scored["evaluation"]["marketWin"]["hits"], 5)
        self.assertAlmostEqual(sum(r["formWin"] for r in snapshot["rows"]), 1)
        self.assertEqual(scored["captured"], self.now.isoformat())
        self.assertEqual(update([], MODEL, lambda:after, self.get)["history"], [])

    def test_connections(self):
        name = max(MODEL["connections"]["driver"], key=MODEL["connections"]["driver"].get)
        before = {r["number"]: r["formWin"] for r in self.run_model()["rows"]}
        self.field[4].update(driver=name.lower(), entraineur="NOBODY")
        after = {r["number"]: r["formWin"] for r in self.run_model()["rows"]}
        self.assertGreater(after[5], before[5])

    def test_stale_and_future_odds(self):
        for delta in (-3601, 300):
            self.field[0]["dernierRapportDirect"]["dateRapport"] = (self.now.timestamp()+delta)*1000
            self.assertFalse(self.run_model()["blend"])

    def test_refuse_result_leakage(self):
        self.race["ordreArrivee"] = [[2]]
        with self.assertRaises(ValueError):
            self.run_model()

    def test_cutoff(self):
        self.now += timedelta(minutes=10)
        with self.assertRaises(ValueError):
            self.run_model()

    def test_corrupt_field(self):
        for patch in (dict(numPmu=2), dict(statut="UNKNOWN")):
            self.field[0].update(patch)
            with self.assertRaises(ValueError):
                self.run_model()
            self.field[0]["numPmu"] = 1

    def test_partial(self):
        self.field.pop(0)
        with self.assertRaises(ValueError):
            self.run_model()

    def test_tied_result(self):
        snapshot = self.run_model()
        self.race.update(arriveeDefinitive=True, ordreArrivee=[[1,2],[3],[4],[5],[6]])
        settle(snapshot, self.card)
        self.assertNotIn("evaluation", snapshot)

    def test_failure_retains_history(self):
        prev = self.run_model()
        result = update([prev], MODEL, lambda:self.now, lambda url:{})
        self.assertEqual(result["history"], [prev])
        self.assertTrue(result["issues"])
