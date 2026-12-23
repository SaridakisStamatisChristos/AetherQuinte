"""Freeze the scoring rule before joining historical evaluation data."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from train import fit, archive, NAMES, TROT, groups
from quinte.selectivity import describe, decide, COLUMNS


def describe_fields(d,weights):
    starts,sizes=groups(d)
    x=d[NAMES].to_numpy()
    keys=d.key.to_numpy()
    disc=d.discipline.to_numpy()
    for start,n in zip(starts,sizes):
        if keys[start]!=keys[start+n-1]:
            raise ValueError("Noncontiguous race")
        values,order=describe(x[start:start+n],disc[start],weights)
        yield keys[start],values,start+order


def calibrate(d):
    if d.year.max()!=2022 or not d.key.is_monotonic_increasing:
        raise ValueError("Use chronological data ending in 2022")
    early=d[d.year<=2020]
    weights={name:fit(early[early.discipline.isin(TROT)==flag])
             for name,flag in [("trot",True),("gallop",False)]}
    train=d[d.year.eq(2021)]
    train=train[train.groupby("key").number.transform("size")>=10]
    labels=train.ranked.to_numpy()
    rows=list(describe_fields(train,weights))
    x=np.stack([r[1] for r in rows])
    y=np.array([np.count_nonzero(labels[r[2]]) for r in rows])
    mean=x.mean(axis=0)
    scale=x.std(axis=0).clip(min=1e-6)
    z=(x-mean)/scale
    beta=np.linalg.solve(z.T@z+100*np.eye(len(COLUMNS)),z.T@(y-y.mean()))
    cal=d[d.year.eq(2022)&d.quinte]
    cx=np.stack([v for _,v,_ in describe_fields(cal,weights)])
    scores=y.mean()+(cx-mean)/scale@beta
    return dict(columns=COLUMNS,form=weights,mean=mean.tolist(),scale=scale.tolist(),
                intercept=float(y.mean()),beta=beta.tolist(),cutoff=float(np.quantile(scores,.75)),
                train_races=len(y),calibration_races=len(cx))


def freeze(d):
    model=calibrate(d[d.year<=2022])
    Path("benchmarks/v6-model.json").write_text(json.dumps(model,indent=2)+"\n")
    cards=d[d.year.between(2023,2026)&d.quinte].drop(columns="ranked")
    rows=[(k,*decide(v,model),int(v[0])) for k,v,_ in describe_fields(cards,model["form"])]
    result=pd.DataFrame(rows,columns=["key","score","selected","size"])
    print(model["train_races"],model["calibration_races"],model["cutoff"],result.selected.sum())
    result.to_csv("benchmarks/v6-decisions.csv",index=False)
    return result


def summarize(d,decisions,ledger,predictions):
    """Report all comparisons, including a field-size matched contrast."""
    if len(decisions)!=1187 or len(ledger)!=1187*32 or ledger.duplicated(["key","engine","k"]).any():
        raise ValueError("Invalid benchmark")
    results={k:set(f.loc[f.ranked.gt(0),"number"]) for k,f in d[d.quinte & d.year.ge(2023)].groupby("key")}
    joined=ledger.merge(decisions,on="key",validate="m:1",how="left")
    if joined.selected.isna().any():
        raise ValueError("Unpaired races")
    rows=[]
    for (engine,k),g in joined.groupby(["engine","k"]):
        g=g.copy()
        g["hits"]=[len(results[key]&set(predictions[key][engine][:k])) for key in g.key]
        if len(g)!=1187 or not (g.hits.eq(5)==g.five).all():
            raise ValueError("Bad predictions")
        for subset,b in [("all",g),("selected",g[g.selected]),("skipped",g[~g.selected])]:
            reduced=b.drop(b.gross.idxmax())
            rows.append(dict(engine="v4" if engine=="selector" else engine,picks=k,subset=subset,
                races=len(b),avg_hits=b.hits.mean(),random_hits=(5*np.minimum(b["size"],k)/b["size"]).mean(),
                all_five=b.five.sum(),exact=b.exact.sum(),cost_eur=b.cost.sum()/100,
                gross_eur=b.gross.sum()/100,net_eur=b.net.sum()/100,roi_pct=100*b.net.sum()/b.cost.sum(),
                best_race=b.loc[b.gross.idxmax(),"key"],roi_ex_best_pct=100*reduced.net.sum()/reduced.cost.sum()))
    out=pd.DataFrame(rows).sort_values(["engine","picks","subset"])
    out.to_csv("benchmarks/v6-results.csv",index=False,float_format="%.5f")
    return out


if __name__=="__main__":
    df=archive().reset_index(drop=True)
    frozen=freeze(df)
    summarize(df,frozen,pd.read_csv("cache/ledger.csv"),json.loads(Path("cache/twelve.json").read_text()))


def standardize(decisions,ledger):
    """Compare equal field sizes using selected frequencies as standard weights."""
    rows=[]
    for (engine,k),g in ledger.merge(decisions,on='key').groupby(['engine','k']):
        by=g.groupby(['size','selected']).five.agg(['mean','size']).unstack().dropna()
        weight=by['size'][True]
        rows.append(dict(engine='v4' if engine=='selector' else engine,picks=k,
                         selected=int(weight.sum()),skipped=int(by['size'][False].sum()),
                         selected_pct=100*np.average(by['mean'][True],weights=weight),
                         skipped_standardized_pct=100*np.average(by['mean'][False],weights=weight)))
    out=pd.DataFrame(rows)
    out.to_csv('benchmarks/v6-field-size.csv',index=False,float_format='%.4f')
    return out


if __name__=="__main__":
    standardize(frozen,pd.read_csv('cache/ledger.csv'))
