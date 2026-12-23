"""Audit a single V5 list per race on the locked V2–V4 cohort."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from joint import TROT, archive, prepare, design, fit_stages, ensemble, temporal_models, assess
from selector import actual, learn, predict as prior_predictions
from train import read
import set_model


def cards(frame, x, raw):
    frame=frame.reset_index(drop=True)
    people=pd.concat(read("participants","raceKey numPmu entraineur"),ignore_index=True)
    ids=people.rename(columns={"raceKey":"key","numPmu":"number"})
    trainer=frame[["key","number"]].merge(ids,how="left",on=["key","number"],
                                          validate="1:1").entraineur
    trainer=pd.factorize(trainer)[0]
    ctx=x[["form","draw","age","rest"]].fillna({"rest":90}).to_numpy(dtype=float)
    ctx[:,3]=np.log1p(ctx[:,3])
    return [(raw[f.index],ctx[f.index],trainer[f.index],f.discipline.iloc[0] in TROT)
            for _,f in frame.groupby("key",sort=False)]


def fit_sets(d,x,raw):
    if not d.year.eq(2022).all():
        raise ValueError("Expected calibration year 2022")
    fields=cards(d,x,raw)
    ranks=[f.ranked.to_numpy() for _,f in d.groupby("key",sort=False)]
    return set_model.fit(fields,ranks)


def forecast(frame,x,raw,beta,stages):
    if "ranked" in frame or len(x)!=len(frame) or len(frame)!=len(raw):
        raise ValueError("Unlabeled aligned fields required")
    inputs=cards(frame,x,raw)
    output={}
    for (key,f),card in zip(frame.groupby("key",sort=False),inputs,strict=True):
        order,p=set_model.predict(card,beta,stages)
        pick=f.number.to_numpy()[order].astype(int).tolist()
        if len(pick)!=5 or len(set(pick))!=5 or key in output:
            raise ValueError("Expected one distinct ordered five per race")
        output[key]=dict(pick=pick,probability=p)
    return output


def audit(frame,prior,decisions,directory):
    from selector import score
    reference=json.loads(Path("benchmarks/selector.json").read_text())
    summary,records=score(frame,prior)
    if summary!=reference or set(records)!=set(decisions):
        raise ValueError("Unmatched cohort or historical score")
    rows=[]
    for key,f in frame.groupby("key",sort=False):
        result=assess(actual(f),decisions[key]["pick"])
        records[key]["v5"]=result
        rows.append([key,result["hits"],result["exact"]])
    pd.DataFrame(rows,columns=["race","hits","exact"]).to_csv(directory/"v5-ledger.csv",index=False)
    for year,row in summary["results"].items():
        subset=[r["v5"] for k,r in records.items() if year=="total" or k.startswith(year)]
        row["v5"]=dict(anyOrder=sum(s["anyOrder"] for s in subset),
                       exact=sum(s["exact"] for s in subset),
                       winners=sum(s["winner"] for s in subset),
                       meanHits=round(float(np.mean([s["hits"] for s in subset])),5),
                       distribution=np.bincount([s["hits"] for s in subset],minlength=6).tolist())
    for name in ("anyOrder","exact"):
        summary[name+"Keys"]["v5"]=[k for k,r in records.items() if r["v5"][name]]
    print(json.dumps(summary,allow_nan=False))
    (directory/"v5-report.json").write_text(json.dumps(summary,indent=2)+"\n")


def replay(d,x,raw,beta,stages,gate,directory):
    test=d.year.between(2023,2026) & d.quinte
    frame=d.loc[test,["key","number","discipline"]]
    decisions=forecast(frame,x[test],raw,beta,stages)
    (directory/"v5-picks.json").write_text(json.dumps(decisions,allow_nan=False))
    prior=prior_predictions(frame,raw,stages,gate)
    audit(d[test],prior,decisions,directory)


if __name__=="__main__":
    dev=Path("cache/calibration")
    final=Path("cache/set-model")
    final.mkdir(exist_ok=True,parents=True)
    data=archive().reset_index(drop=True)
    features=prepare(data)
    temporal_models(data,features,dev)
    v=data.year.eq(2022)
    raw=design(data[v],features[v],dev)
    beta=fit_sets(data[v],features[v],raw)
    (final/"v5-weights.json").write_text(json.dumps(dict(zip(set_model.NAMES,beta)),indent=2)+"\n")
    coefficients=fit_stages(data[v],raw)
    gate=learn(data[v],raw)
    (final/"stages.json").write_text(json.dumps(coefficients.tolist()))
    ensemble(data,features,final)
    hold=data.year.between(2023,2026) & data.quinte
    replay(data,features,design(data[hold],features[hold],final),beta,coefficients,gate,final)
