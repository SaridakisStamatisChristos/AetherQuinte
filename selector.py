"""One pre-race decision between two frozen lists per field."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from joint import archive, prepare, temporal_models, ensemble, design, fit_stages, decode, assess, TROT

FEATURES = ["trot","size","spread","first_gap","fifth_gap","membership_delta",
            "order_delta","different_runners","different_slots","same_winner",
            "place_strength","ranking_strength","win_strength"]


def candidates(numbers, signals, trot, stages):
    """No outcomes, dates or identifiers enter the gate."""
    raw = signals[:, :3]
    z = raw / raw.std(axis=0, ddof=1).clip(min=.001)
    membership = z @ [.65,.25,.10]
    order = z @ [.15,.45,.40]
    ranked = np.argsort(-membership, kind="stable")
    a = ranked[:5]
    a = a[np.argsort(-order[a], kind="stable")]
    b = np.asarray(decode(signals @ stages.T)[0])
    diff = raw[b].mean(axis=0)-raw[a].mean(axis=0)
    weights = np.arange(5,0,-1)/15
    features = [float(trot), len(numbers), raw[:,0].std(),
                membership[ranked[0]]-membership[ranked[1]],
                membership[ranked[4]]-membership[ranked[5]],
                membership[b].mean()-membership[a].mean(), (order[b]-order[a])@weights,
                5-len(set(a)&set(b)), int((a!=b).sum()), float(a[0]==b[0]), *diff]
    return numbers[a].tolist(), numbers[b].tolist(), np.asarray(features)


def actual(frame):
    return frame.loc[frame.ranked.gt(0)].sort_values("ranked").number.astype(int).tolist()


def reward(truth, pick):
    # Dense supervision because exact five-place events are extremely sparse.
    hits = len(set(truth)&set(pick))
    slots = sum(a==b for a,b in zip(truth,pick))
    return (hits/5)**3 + .25*slots/5


def learn(frame, signals):
    if not frame.year.eq(2022).all() or len(frame)!=len(signals):
        raise ValueError("Selector training requires 2022 only")
    frame = frame.reset_index(drop=True)
    quarter = (frame.key.str[5:7].astype(int).to_numpy()-1)//3
    rows, targets, counts = [], [], []
    for q in (1,2,3):
        past = quarter<q
        stages = fit_stages(frame[past], signals[past])
        before = len(rows)
        for _, f in frame[quarter==q].groupby("key", sort=False):
            if len(f)<10:
                continue
            a,b,x = candidates(f.number.to_numpy(), signals[f.index],
                               f.discipline.iloc[0] in TROT, stages)
            if a == b:
                continue
            truth = actual(f)
            rows.append(x)
            targets.append(reward(truth,b)-reward(truth,a))
        counts.append(len(rows)-before)
        print("Quarter",q+1,counts[-1],flush=True)
    x = np.asarray(rows)
    mean = x.mean(axis=0)
    scale = x.std(axis=0).clip(min=1e-6)
    z = (x-mean)/scale
    beta = np.linalg.solve(z.T@z + 500*np.eye(len(FEATURES)), z.T@targets)
    return dict(features=FEATURES, mean=mean.tolist(), scale=scale.tolist(),
                beta=beta.tolist(), intercept=float(np.mean(targets)), counts=counts)


def choose(a,b,x,model):
    if model["features"] != FEATURES or not np.isfinite(x).all():
        raise ValueError("Invalid selector inputs")
    advantage = (x-model["mean"])/model["scale"] @ model["beta"] + model["intercept"]
    if not np.isfinite(advantage):
        raise ValueError("Invalid advantage")
    return ("v3", b) if a!=b and advantage>0 else ("v2", a)


def predict(frame, signals, stages, model):
    if "ranked" in frame or len(frame)!=len(signals):
        raise ValueError("Prediction requires unlabeled, aligned fields")
    predictions = {}
    for key,f in frame.reset_index(drop=True).groupby("key",sort=False):
        a,b,x = candidates(f.number.to_numpy(),signals[f.index],
                           f.discipline.iloc[0] in TROT,stages)
        source, pick = choose(a,b,x,model)
        predictions[key] = dict(v2=a,v3=b,selector=pick,source=source)
    return predictions


def score(frame, predictions):
    reference = json.loads(Path("benchmarks/joint.json").read_text())
    records = {}
    modes = ("v2","v3","selector")
    for key, f in frame.groupby("key",sort=False):
        p = predictions[key]
        if p["source"] not in modes[:2] or p["selector"] != p[p["source"]]:
            raise ValueError("Mixed or multiple selections")
        truth = actual(f)
        records[key] = {m:assess(truth,p[m]) for m in modes}
        records[key].update(source=p["source"], identical=p["v2"]==p["v3"])
    if len(predictions)!=len(records) or len(records)!=1187:
        raise ValueError("Wrong number of forecasts")
    summary = {}
    for year in ("2023","2024","2025","2026","total"):
        subset = [r for key,r in records.items() if year=="total" or key.startswith(year)]
        row = dict(races=len(subset), identical=sum(r["identical"] for r in subset))
        for mode in modes:
            scores = [r[mode] for r in subset]
            row[mode] = dict(anyOrder=sum(s["anyOrder"] for s in scores),
                             exact=sum(s["exact"] for s in scores),
                             winners=sum(s["winner"] for s in scores),
                             meanHits=round(float(np.mean([s["hits"] for s in scores])),5))
        for mode, old in [("v2","v2"),("v3","joint")]:
            if any(reference["results"][year][old][k]!=v for k,v in row[mode].items()):
                raise ValueError("Prior results differ")
            row[mode]["selectedWhenDifferent"] = sum(
                r["source"]==mode and not r["identical"] for r in subset)
        summary[year]=row
    matches={m:[k for k,r in records.items() if r[m]["anyOrder"]] for m in modes}
    exact={m:[k for k,r in records.items() if r[m]["exact"]] for m in modes}
    if (matches["v2"]!=reference["anyOrderKeys"]["v2"] or
            matches["v3"]!=reference["anyOrderKeys"]["joint"] or
            exact["v3"]!=reference["exactKeys"]):
        raise ValueError("Baseline matches differ")
    return dict(results=summary,anyOrderKeys=matches,exactKeys=exact),records


def replay(d, x, final, stages, model):
    test=d.year.between(2023,2026) & d.quinte
    cards=d.loc[test,["key","number","discipline"]]
    decisions=predict(cards,design(cards,x[test],final),stages,model)
    (final/"decisions.json").write_text(json.dumps(decisions))
    summary,records=score(d[test],decisions)
    (final/"selector-paired.json").write_text(json.dumps(records))
    (final/"selector-report.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary))


if __name__=="__main__":
    dev=Path("cache/calibration")
    final=Path("cache/selector")
    final.mkdir(exist_ok=True,parents=True)
    data=archive().reset_index(drop=True)
    features=prepare(data)
    temporal_models(data,features,dev)
    v=data.year.eq(2022)
    raw=design(data[v],features[v],dev)
    gate=learn(data[v],raw)
    (final/"gate.json").write_text(json.dumps(gate,indent=2)+"\n")
    coefficients=fit_stages(data[v],raw)
    (final/"stages.json").write_text(json.dumps(coefficients.tolist()))
    ensemble(data,features,final)
    replay(data,features,final,coefficients,gate)
