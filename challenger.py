"""Reproduce the v1 field selection and evaluate a frozen multi-objective ensemble."""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from quinte.history import build
from train import NAMES, TROT, archive, fit, groups, read, REV


def prepare(d):
    participants = "raceKey numPmu nom driver entraineur proprietaire sexe handicapDistance nombreCourses nombrePlaces gainsCarriere"
    people = pd.concat(read("participants", participants), ignore_index=True)
    people.rename(columns={"raceKey":"key","numPmu":"number"}, inplace=True)
    for k in ["nom","driver","entraineur","proprietaire","sexe"]:
        people[k] = people[k].fillna("UNKNOWN").astype("category")
    fields = pd.concat(read("courses", "raceKey distance montantPrix hippodrome corde categorieParticularite"))
    f = d.merge(people, on=["key","number"], how="left", validate="1:1").merge(
        fields.rename(columns={"raceKey":"key"}), on="key", how="left", validate="m:1")
    if not f.key.equals(d.key.reset_index(drop=True)) or f.nom.isna().any():
        raise ValueError("Field identity mismatch")
    f["day"] = pd.to_datetime(f.key.str[:10]).to_numpy().astype("datetime64[D]").astype(int)
    return build(f)


def ensemble(d, x, directory, *, cutoff=2022):
    """Fixed weights. Membership determines the five, ordinal scores order them."""
    train = d.year.le(cutoff)
    holdout = d.year.between(cutoff+1, 2026) & d.quinte
    target = d.loc[train, "ranked"].to_numpy()
    lengths = groups(d[train])[1]
    test = d[holdout].reset_index(drop=True)
    predictors = x.loc[train]
    xt = x.loc[holdout]
    signals = {}
    params = dict(num_threads=5, learning_rate=.065, num_leaves=31,
                  min_data_in_leaf=250, max_bin=63, feature_fraction=.80,
                  lambda_l2=10, seed=1729, deterministic=True, force_col_wise=True, verbosity=-1)
    for name, labels, objective in [
        ("place", (target > 0).astype(int), "binary"),
        ("order", np.where(target > 0, 6-target, 0), "rank_xendcg"),
        ("win", (target == 1).astype(int), "binary")]:
        print("Fitting", name, flush=True)
        data = lgb.Dataset(predictors, label=labels,
                           group=lengths if objective == "rank_xendcg" else None)
        model = lgb.train(dict(params, objective=objective), data, num_boost_round=160)
        model.save_model(str(directory / (name+".txt")))
        raw = pd.Series(model.predict(xt, raw_score=True, num_threads=5))
        fields = raw.groupby(test.key, sort=False)
        signals[name] = (raw-fields.transform("mean"))/fields.transform("std").clip(lower=.001)
        del model, data
    test["selection"] = .65*signals["place"] + .25*signals["order"] + .10*signals["win"]
    test["sequence"] = .15*signals["place"] + .45*signals["order"] + .40*signals["win"]
    return test


def picks(frame, membership, ordering):
    first = frame.nlargest(5, membership, keep="first")
    return first.sort_values(ordering, ascending=False, kind="stable").number.astype(int).tolist()


def assess(actual, forecast):
    if len(set(actual)) != 5 or len(set(forecast)) != 5 or len(actual) != 5 or len(forecast) != 5:
        raise ValueError("Expected five distinct runners")
    hits = len(set(actual).intersection(forecast))
    return dict(hits=hits, anyOrder=int(hits == 5), exact=int(actual == forecast),
                winner=int(actual[0] == forecast[0]))


def comparison(d, test):
    from scipy.stats import binomtest

    held = d[d.year.between(2023, 2026) & d.quinte].reset_index(drop=True)
    if not held[["key","number","ranked"]].equals(test[["key","number","ranked"]]):
        raise ValueError("Mismatched holdout")
    for is_trot in [True, False]:
        train = d[(d.year <= 2022) & (d.discipline.isin(TROT) == is_trot)]
        selected = test.discipline.isin(TROT) == is_trot
        test.loc[selected,"baseline"] = test.loc[selected,NAMES].to_numpy() @ fit(train)
    records = []
    for key, f in test.groupby("key", sort=False):
        actual = f[f.ranked.gt(0)].sort_values("ranked").number.astype(int).tolist()
        old = picks(f, "baseline", "baseline")
        new = picks(f, "selection", "sequence")
        records.append(dict(key=key, year=int(f.year.iloc[0]),
                            baseline=assess(actual,old), challenger=assess(actual,new)))
    outputs = {}
    for year in [2023,2024,2025,2026,"total"]:
        subset = [r for r in records if r["year"] == year or year == "total"]
        report = {"races":len(subset)}
        for name in ("baseline","challenger"):
            obs = pd.DataFrame([r[name] for r in subset])
            report[name] = dict(anyOrder=int(obs.anyOrder.sum()), exact=int(obs.exact.sum()),
                                winners=int(obs.winner.sum()), meanHits=round(obs.hits.mean(),5),
                                distribution=np.bincount(obs.hits,minlength=6).tolist())
        outputs[str(year)] = report
    for metric in ["anyOrder","exact"]:
        delta = [r["challenger"][metric]-r["baseline"][metric] for r in records]
        won, lost = delta.count(1), delta.count(-1)
        outputs["total"][metric] = dict(gained=won, lost=lost,
            pairedP=binomtest(won, won+lost).pvalue if won+lost else 1.)
    baseline = outputs["total"]["baseline"]
    if baseline["distribution"] != [36,263,491,319,76,2] or baseline["exact"] != 0:
        raise ValueError("Original benchmark failed to reproduce")
    matches = {name:[r["key"] for r in records if r[name]["anyOrder"]]
               for name in ("baseline","challenger")}
    return dict(revision=REV, results=outputs, matches=matches), records


def write_report(d, test, directory):
    report, records = comparison(d, test)
    (directory/"comparison.json").write_text(json.dumps(report,indent=2)+"\n")
    (directory/"paired.json").write_text(json.dumps(records))
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    directory = Path("cache/experiment")
    directory.mkdir(exist_ok=True, parents=True)
    df = archive().reset_index(drop=True)
    scored = ensemble(df, prepare(df), directory)
    write_report(df, scored, directory)
