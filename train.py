"""Fit regularized race-conditional logit models and publish aggregate diagnostics."""
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from quinte.features import NAMES, TROT, features, matrix

REV = "66a287c42bb25fcc75ad331f9afe1488056413de"
BASE = f"https://huggingface.co/datasets/annaelmoussa/horse-racing-france/resolve/{REV}/data/parquet"


def read(table, columns):
    Path("cache").mkdir(exist_ok=True)
    for i in range(5):
        path = Path(f"cache/{table}-{i:04}.parquet")
        if not path.exists():
            print("Reading", path, flush=True)
            with urllib.request.urlopen(f"{BASE}/{path.name}", timeout=120) as stream:
                import shutil
                with path.with_suffix(".tmp").open("wb") as target:
                    shutil.copyfileobj(stream, target)
            path.with_suffix(".tmp").replace(path)
        yield pd.read_parquet(path, columns=columns.split())


def finish(raw):
    try:
        order = json.loads(raw) if isinstance(raw, str) else raw
        if len(order) >= 5 and all(len(g) == 1 for g in order[:5]):
            return [int(g[0]) for g in order[:5]]
    except (ValueError, TypeError, IndexError):
        pass
    return []


def archive():
    cols = "raceKey date discipline ordreArrivee arriveeDefinitive"
    races = pd.concat(read("courses", cols)).set_index("raceKey", verify_integrity=True)
    races = races[races.arriveeDefinitive.eq(True)].copy()
    races["order"] = races.ordreArrivee.map(finish)
    races = races[races.order.str.len().eq(5)]
    races["year"] = pd.to_datetime(races.date).dt.year
    keys = set()
    for part in read("rapports", "raceKey typePari"):
        keys.update(part.loc[part.typePari.str.contains("QUINTE", na=False), "raceKey"])
    races["quinte"] = races.index.isin(keys)
    print("Final fields", len(races), "Quinte", int(races.quinte.sum()), flush=True)
    chunks = []
    cols = "raceKey numPmu statut musique age placeCorde nombreCourses nombreVictoires"
    for part in read("participants", cols):
        part = part.loc[part.statut.eq("PARTANT") & part.raceKey.isin(races.index)]
        arr = matrix([features(*r) for r in part.iloc[:, 3:].fillna(
            {"musique": "", "age": 5, "placeCorde": 8, "nombreCourses": 0,
             "nombreVictoires": 0}).itertuples(index=False, name=None)])
        df = pd.DataFrame(arr, columns=NAMES)
        df["key"] = part.raceKey.to_numpy()
        df["number"] = part.numPmu.to_numpy()
        chunks.append(df)
    df = pd.concat(chunks).sort_values(["key", "number"], ignore_index=True)
    rank = {(k, n): i+1 for k, order in races.order.items() for i, n in enumerate(order)}
    df["ranked"] = [rank.get(pair, 0) for pair in zip(df.key, df.number)]
    group = df.groupby("key", sort=False)
    valid = (group.ranked.transform("sum") == 15) & group.number.transform("size").between(6,24)
    if df.duplicated(["key", "number"]).any():
        raise ValueError("Duplicate starters")
    return df[valid].join(races[["discipline", "year", "quinte"]], on="key")


def groups(df):
    lengths = df.groupby("key", sort=False).size().to_numpy()
    idx = np.cumsum(lengths) - lengths
    return idx, lengths


def fit(df, penalty=20):
    x = df[NAMES].to_numpy(dtype=float)
    y = df.ranked.eq(1).to_numpy(dtype=float)
    idx, sizes = groups(df)
    if len(idx) == 0 or not np.all(np.add.reduceat(y, idx) == 1):
        raise ValueError("Expected one winner per race")

    def loss(b):
        z = x @ b
        z -= np.repeat(np.maximum.reduceat(z, idx), sizes)
        w = np.exp(z)
        total = np.add.reduceat(w, idx)
        residual = w / np.repeat(total, sizes) - y
        return (np.log(total).sum() - z @ y + penalty * (b @ b) / 2,
                x.T @ residual + penalty * b)

    result = minimize(loss, np.zeros(len(NAMES)), method="L-BFGS-B", jac=True)
    if not result.success:
        raise RuntimeError(result.message)
    return result.x.round(7).tolist()


def evaluate(df, beta):
    z = df[NAMES].to_numpy() @ beta
    idx, sizes = groups(df)
    z -= np.repeat(np.maximum.reduceat(z, idx), sizes)
    p = np.exp(z) / np.repeat(np.add.reduceat(np.exp(z), idx), sizes)
    stats = []
    ranks = df.ranked.to_numpy()
    for start, n in zip(idx, sizes):
        field = slice(start, start+n)
        r = ranks[field]
        pred = r[np.argsort(-p[field], kind="stable")[:5]]
        stats.append([pred[0] == 1, (pred > 0).sum(), 25/n,
                      -np.log(p[field][r == 1][0]), np.log(n)])
    return np.asarray(stats).reshape(-1, 5)


def train(df):
    models, results = {}, {}
    for name, part in df.groupby(np.where(df.discipline.isin(TROT), "trot", "gallop")):
        print(name, len(part), flush=True)
        beta = fit(part[part.year <= 2022])
        for year in (2023, 2024, 2025, 2026):
            for subset in ("all", "quinte"):
                test = part[part.year.eq(year)]
                if subset == "quinte":
                    test = test[test.quinte]
                if not test.empty:
                    results.setdefault(f"{year}-{subset}", []).append(evaluate(test, beta))
        models[str(name)] = fit(part)
    metrics = {}
    for key, arrays in results.items():
        scores = np.vstack(arrays)
        metrics[key] = dict(zip(["winner", "hits", "randomHits", "loss", "randomLoss"],
                                scores.mean(axis=0).round(5).tolist()), races=len(scores))
    return dict(revision=REV, features=NAMES, models=models, metrics=metrics,
                races=int(df.key.nunique()), runners=len(df))


if __name__ == "__main__":
    model = train(archive())
    if not model["metrics"].get("2025-quinte"):
        raise ValueError("Missing Quinté+ evaluation")
    Path("model.json").write_text(json.dumps(model, indent=2))
    print("MODEL", json.dumps(model, allow_nan=False))
