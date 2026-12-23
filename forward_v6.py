"""Append a timestamped first observation; never backfill a missed card."""
from datetime import datetime
import json
from pathlib import Path
from quinte.feed import PARIS, programme, fetch
from quinte.forecast import forecast
from quinte.features import NAMES
from quinte.selectivity import describe, decide


def capture(card, field, model, now):
    snapshot=forecast(card,field,dict(features=NAMES,models=model["form"],revision="v6"),now)
    # Use the same feature representation as the historical form proxy.
    from quinte.features import features,matrix
    starters=sorted([p for p in field if p["statut"]=="PARTANT"],key=lambda p:int(p["numPmu"]))
    values,order=describe(matrix([features(p.get("musique"),p.get("age"),p.get("placeCorde"),
                      p.get("nombreCourses"),p.get("nombreVictoires")) for p in starters]),
                      card["discipline"],model["form"])
    score,selected=decide(values,model)
    numbers=[int(p["numPmu"]) for p in starters]
    return dict(id=card["id"],start=card["start"],captured=snapshot["captured"],
                score=score,selected=selected,size=len(numbers),
                proxy=[numbers[i] for i in order])


def update(records,model,clock=lambda:datetime.now(PARIS),get=fetch):
    today=clock().date()
    dates={today}|{datetime.fromisoformat(r["start"]).date() for r in records.values()
                   if "hits" not in r and "excluded" not in r}
    for day in sorted(dates):
        for card in programme(day,get):
            key=card["id"]
            start=datetime.fromisoformat(card["start"])
            if key not in records:
                if clock()<start:
                    field=get(card["url"])["participants"]
                    records[key]=capture(card,field,model,clock())
                continue
            r=records[key]
            if "hits" in r or "excluded" in r or clock()<start:
                continue
            race=card["race"]
            if not race.get("arriveeDefinitive"):
                continue
            order=race.get("ordreArrivee") or []
            if datetime.fromisoformat(r["captured"])>=start or len(order)<5 or any(len(g)!=1 for g in order[:5]):
                r["excluded"]="Invalid cutoff or ambiguous finish"
                continue
            r["hits"]=len(set(r["proxy"])&{int(g[0]) for g in order[:5]})
    return records


if __name__=="__main__":
    path=Path("benchmarks/v6-forward.json")
    records=json.loads(path.read_text()) if path.exists() else {}
    result=update(records,json.loads(Path("benchmarks/v6-model.json").read_text()))
    path.write_text(json.dumps(result,indent=2)+"\n")
