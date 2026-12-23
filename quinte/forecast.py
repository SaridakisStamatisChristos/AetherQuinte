"""Pre-start forecasts and strictly prospective scoring."""
from datetime import datetime
import math

import numpy as np

from .features import NAMES, TROT, features, matrix, person
from .probability import podium


def active(field, declared):
    numbers = [int(p["numPmu"]) for p in field]
    if len(set(numbers)) != len(field) or min(numbers) < 1:
        raise ValueError("Invalid starter numbers")
    if any(p["statut"] not in {"PARTANT", "NON_PARTANT"} for p in field):
        raise ValueError("Unknown starter status")
    starters = [p for p in field if p["statut"] == "PARTANT"]
    if declared not in {len(field), len(starters)} or len(starters) < 5:
        raise ValueError("Incomplete field")
    return starters


def odds(p, now):
    report = p.get("dernierRapportDirect") or {}
    value = float(report.get("rapport") or 0)
    stamp = float(report.get("dateRapport") or 0) / 1000
    if math.isfinite(value) and value >= 1 and 0 <= now.timestamp()-stamp <= 3600:
        return value
    return None


def forecast(card, field, model, now):
    race = card["race"]
    if (now >= datetime.fromisoformat(card["start"]) or race.get("ordreArrivee")
            or race["categorieStatut"] != "A_PARTIR" or race["statut"] != "PROGRAMMEE"):
        raise ValueError("Race closed")
    if model["features"] != NAMES:
        raise ValueError("Feature version mismatch")
    runners = active(field, race["nombreDeclaresPartants"])
    group = "trot" if card["discipline"] in TROT else "gallop"
    drivers, trainers = (model["connections"][k] for k in ("driver", "trainer"))
    x = matrix([features(p.get("musique"), p.get("age"), p.get("placeCorde"),
                         p.get("nombreCourses"), p.get("nombreVictoires"), p.get("nombrePlaces"),
                         (p.get("gainsParticipant") or {}).get("gainsCarriere"),
                         drivers.get(person(p.get("driver")), 0),
                         trainers.get(person(p.get("entraineur")), 0)) for p in runners])
    effects = (x - x.mean(axis=0)) * model["models"][group]
    form = effects.sum(axis=1)
    prices = [odds(p, now) for p in runners]
    blend = all(prices)
    # A geometric pool preserves the relative direction of both signals.
    score = .5 * (form - np.log(prices)) if blend else form
    probabilities = podium(np.exp(score-score.max()))
    form_p = np.exp(form - form.max())
    form_p /= form_p.sum()
    if blend:
        market_p = 1 / np.array(prices)
        market_p /= market_p.sum()
    rows = []
    for i in np.argsort(-score, kind="stable"):
        strongest = int(np.abs(effects[i]).argmax())
        rows.append(dict(number=int(runners[i]["numPmu"]),
                         win=float(probabilities[i, 0]), top3=float(probabilities[i, 1]),
                         top5=float(probabilities[i, 2]), factor=NAMES[strongest],
                         effect=float(effects[i, strongest]),
                         formWin=float(form_p[i]),
                         marketWin=float(market_p[i]) if blend else None,
                         formRank=int((form > form[i]).sum()+1),
                         marketRank=int((np.array(prices) < prices[i]).sum()+1) if blend else None))
    result = {k:v for k,v in card.items() if k not in {"race", "url"}}
    return dict(result, captured=now.isoformat(), rows=rows, blend=blend,
                model=f"{model['version']}-{model['revision'][:10]}", withdrawn=len(field)-len(rows))


def settle(snapshot, card):
    race = card["race"]
    if snapshot["id"] != card["id"] or not race.get("arriveeDefinitive"):
        return
    if datetime.fromisoformat(snapshot["captured"]) >= datetime.fromisoformat(card["start"]):
        return
    order = race.get("ordreArrivee") or []
    if len(order) < 5 or any(len(group) != 1 for group in order[:5]):
        return
    actual = [int(group[0]) for group in order[:5]]
    numbers = [r["number"] for r in snapshot["rows"]]
    if not set(actual).issubset(numbers) or len(set(actual)) != 5:
        return
    snapshot["evaluation"] = dict(hits=len(set(actual) & set(numbers[:5])),
                                  winner=numbers[0] == actual[0], exact=numbers[:5] == actual,
                                  logLoss=-math.log(snapshot["rows"][numbers.index(actual[0])]["win"]))

    rows = snapshot["rows"]
    for key in ("formWin", "marketWin"):
        if all(r.get(key) for r in rows):
            ranked = sorted(rows, key=lambda r: (-r[key], r["number"]))
            winner = next(r for r in ranked if r["number"] == actual[0])
            snapshot["evaluation"][key] = dict(
                hits=len(set(actual) & {r["number"] for r in ranked[:5]}),
                logLoss=-math.log(winner[key]))
