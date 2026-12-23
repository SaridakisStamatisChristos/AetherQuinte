"""Chronological features. Every entity history is frozen at the prior calendar day."""
import numpy as np
import pandas as pd

from .features import NAMES


def prior(df, keys, values):
    """Cumulative sums before each day, including multi-entry trainers safely."""
    daily = values.groupby([df[k] for k in keys + ["day"]], sort=False, observed=True).sum()
    levels = list(range(len(keys)))
    sums = daily.groupby(level=levels, sort=False, observed=True).cumsum()
    totals = sums.groupby(level=levels, sort=False, observed=True).shift(fill_value=0)
    return totals.reindex(pd.MultiIndex.from_frame(df[keys + ["day"]])).reset_index(drop=True)


def build(frame):
    d = frame.reset_index(drop=True)
    if not d.day.is_monotonic_increasing:
        raise ValueError("Expected chronological rows")
    group = d.groupby("key", sort=False)
    n = group.number.transform("size")
    cols = {k: d[k].astype("float32") for k in NAMES}
    cols.update(size=n, number=d.number/n, distance=d.distance, purse=d.montantPrix,
                starts=d.nombreCourses, places=(d.nombrePlaces+2)/(d.nombreCourses+5),
                earnings=d.gainsCarriere, per_start=d.gainsCarriere/(d.nombreCourses+2),
                extra=d.handicapDistance-d.distance)
    for k in ("discipline", "sexe", "corde", "categorieParticularite"):
        cols[k] = d[k].map({name:i for i,name in enumerate(sorted(d.loc[d.year <= 2022,k].dropna().unique()))}).astype(float).fillna(-1)
    for k, s in list(cols.items()):
        if k in ["latest","last three","form","career wins","places","per_start","earnings","age"]:
            cols[k+"_rel"] = s - s.groupby(d.key, sort=False).transform("mean")
            cols[k+"_pct"] = s.groupby(d.key, sort=False).rank(pct=True)
    # Center outcomes at field-specific random expectations before pooling.
    results = pd.DataFrame(dict(count=1., win=d.ranked.eq(1)-1/n, place=d.ranked.gt(0)-5/n,
                                quality=np.log1p(d.montantPrix), field=n))
    for label, keys, shrink in [
        ("driver", ["driver"], 50), ("trainer", ["entraineur"], 50),
        ("stable", ["proprietaire"], 35), ("pair", ["driver","entraineur"], 15),
        ("horse", ["nom"], 5), ("track", ["nom","hippodrome"], 3),
        ("partner", ["nom","driver"], 3), ("specialty", ["nom","discipline"], 3),
        ("local", ["driver","hippodrome"], 20)]:
        h = prior(d, keys, results)
        cols[label+"_runs"] = h["count"].astype("float32")
        for metric in ("win","place"):
            rate = h[metric] / (h["count"]+shrink)
            cols[label+"_"+metric] = rate.astype("float32")
            if label in ("driver","trainer","horse"):
                cols[label+"_"+metric+"_rel"] = (rate-rate.groupby(d.key, sort=False).transform("mean")).astype("float32")
        cols[label+"_class"] = ((h.quality + 10*shrink)/(h["count"]+shrink)).astype("float32")
    # Previous start and short-term form, excluding same-day runs.
    dates = d.groupby(["nom","day"], sort=False, observed=True).agg(
        money=("montantPrix","mean"), dist=("distance","mean"),
        position=("ranked","max")).reset_index()
    dates["success"] = dates.position.gt(0).astype(float)
    hist = dates.groupby("nom", sort=False, observed=True)
    previous = hist[["money","dist","position","day"]].shift()
    previous["recent"] = pd.concat([hist.success.shift(i) for i in range(1,5)], axis=1).mean(axis=1)
    previous.index = pd.MultiIndex.from_frame(dates[["nom","day"]])
    last = previous.reindex(pd.MultiIndex.from_frame(d[["nom","day"]])).reset_index(drop=True)
    cols.update(rest=d.day-last.day, change=d.distance-last.dist, previous=last.position,
                previous_purse=last.money, class_change=d.montantPrix/(last.money+1),
                recent=last.recent)
    return pd.DataFrame({k: v.astype("float32") for k,v in cols.items()}).replace(
        [np.inf,-np.inf], np.nan)
