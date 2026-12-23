"""One ordered seven per engine, preserving the original five as a prefix."""
from itertools import combinations
from math import comb
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.special import softmax

import set_model
from joint import lattice, design, archive, prepare, ensemble
from v5 import cards, prior_predictions, actual

ROOT = Path("cache")
BENCH = Path("benchmarks")
ENGINES = ("v2","v3","selector","v5")


def stage_mass(logits):
    """Sum over all possible orders of each five-set in the V3 model."""
    mass = np.ones(1)
    previous = np.empty((1,0),dtype=int)
    for j,(current,parent) in enumerate(lattice(len(logits))):
        scores = np.broadcast_to(logits[:,j],(len(previous),len(logits))).copy()
        scores[np.arange(len(previous))[:,None],previous] = -np.inf
        transitions = mass[:,None]*softmax(scores,axis=1)
        mass = transitions[parent,current].sum(axis=1)
        previous = current
    if not np.isclose(mass.sum(),1):
        raise ValueError("Invalid probability distribution")
    return mass


def extend(numbers, five, mass):
    """Maximize total covered mass. Break ties by ascending field index."""
    n=len(numbers)
    if n<7 or len(set(five))!=5 or not set(five)<=set(numbers):
        raise ValueError("Invalid field")
    _,mask=set_model.sets(n)
    outside=np.flatnonzero(~np.isin(numbers,five))
    extra=mask[:,outside]
    # A set contributes to a pair when it has zero, one or both of its outsiders.
    count=extra.sum(axis=1)
    singles=extra.T@(mass*(count==1))
    pairs=extra.T@(extra*(mass*(count==2))[:,None])
    left,right=np.triu_indices(len(outside),1)
    best=int(np.argmax(singles[left]+singles[right]+pairs[left,right]))
    marginal=extra.T@mass
    pair=sorted([left[best],right[best]],key=lambda i:-marginal[i])
    return five+numbers[outside[pair]].tolist()


def generate(frame, x, raw):
    if "ranked" in frame:
        raise ValueError("Unlabeled fields required")
    stages=np.array(json.loads((BENCH/"joint-coefficients.json").read_text()))
    gate=json.loads((BENCH/"selector-weights.json").read_text())
    weights=json.loads((BENCH/"v5-weights.json").read_text())
    beta=np.array([weights[k] for k in set_model.NAMES])
    previous=prior_predictions(frame,raw,stages,gate)
    fields=cards(frame,x,raw)
    output={}
    for (key,f),card in zip(frame.groupby("key",sort=False),fields,strict=True):
        nums=f.number.to_numpy(dtype=int)
        p=previous[key]
        z=card[0][:,:3]
        selection=(z/z.std(axis=0,ddof=1).clip(min=.001))@[.65,.25,.10]
        extras=[int(nums[i]) for i in np.argsort(-selection,kind="stable") if nums[i] not in p["v2"]]
        v2=p["v2"]+extras[:2]
        v3=extend(nums,p["v3"],stage_mass(card[0]@stages.T))
        v4=v3 if p["source"]=="v3" else v2
        order,_=set_model.predict(card,beta,stages)
        mass=softmax(set_model.features(*card)@beta)
        v5=extend(nums,nums[order].tolist(),mass)
        output[key]=dict(v2=v2,v3=v3,selector=v4,v5=v5)
    return output


def metrics(truth,pick):
    if len(set(pick))!=7 or len(pick)!=7:
        raise ValueError("Expected seven distinct runners")
    kept=[i for i in pick if i in truth]
    return dict(hits=len(kept),allFive=int(len(kept)==5),relative=int(kept==truth),
                exact=int(pick[:5]==truth),original=int(set(pick[:5])==set(truth)))


def audit(d,output):
    reference=json.loads((BENCH/"v5-report.json").read_text())
    rows=[]
    random=0.
    for key,f in d.groupby("key",sort=False):
        truth=actual(f)
        random+=21/comb(len(f),5)
        for engine in ENGINES:
            pick=output[key][engine]
            if not set(pick)<=set(f.number):
                raise ValueError("Unknown starter")
            rows.append(dict(race=key,engine=engine,pick=" ".join(map(str,pick)),**metrics(truth,pick)))
    df=pd.DataFrame(rows)
    if len(output)!=1187 or len(df)!=1187*4:
        raise ValueError("Incorrect cohort")
    totals={}
    for name,g in df.groupby("engine"):
        for metric,ref in [("original","anyOrderKeys"),("exact","exactKeys")]:
            if g.loc[g[metric]==1,"race"].tolist()!=reference[ref][name]:
                raise ValueError("Five-pick benchmark mismatch")
        totals[name]=dict(distribution=np.bincount(g.hits,minlength=6).tolist(),
                          mean=float(g.hits.mean()),**g[["allFive","relative","exact","original"]].sum().to_dict())
    print(totals,random)
    (ROOT/"seven-report.json").write_text(json.dumps(dict(races=1187,random=random,results=totals),indent=2)+"\n")
    df.to_csv(ROOT/"seven.csv",index=False)


if __name__=="__main__":
    d=archive().reset_index(drop=True)
    x=prepare(d)
    ensemble(d,x,ROOT)
    mask=d.year.between(2023,2026)&d.quinte
    frame=d.loc[mask,["key","number","discipline"]]
    result=generate(frame,x[mask],design(frame,x[mask],ROOT))
    (ROOT/"seven-picks.json").write_text(json.dumps(result))
    audit(d[mask],result)
