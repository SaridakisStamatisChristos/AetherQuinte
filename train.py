"""Fit regularized race-conditional logit models and publish aggregate diagnostics."""
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from quinte.features import NAMES, TROT, features, matrix, person, rating
from quinte.payout import summary, ticket, tiers

REV = "66a287c42bb25fcc75ad331f9afe1488056413de"
BASE = f"https://huggingface.co/datasets/annaelmoussa/horse-racing-france/resolve/{REV}/data/parquet"

CONNECTIONS = ("driver", "trainer")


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
    prices = pd.concat([p[p.typePari.isin(["QUINTE_PLUS", "SIMPLE_GAGNANT"])] for p in read(
        "rapports", "raceKey typePari libelle combinaison dividendePourUnEuro")])
    keys = set(prices.loc[prices.typePari.eq("QUINTE_PLUS"), "raceKey"])
    races["quinte"] = races.index.isin(keys)
    print("Final fields", len(races), "Quinte", int(races.quinte.sum()), flush=True)
    chunks = []
    cols = ("raceKey numPmu statut driver entraineur musique age placeCorde nombreCourses "
            "nombreVictoires nombrePlaces gainsCarriere")
    for part in read("participants", cols):
        part = part.loc[part.statut.eq("PARTANT") & part.raceKey.isin(races.index)]
        arr = [features(*r) for r in part.iloc[:, 5:].fillna(
            {"musique": "", "age": 5, "placeCorde": 8, "nombreCourses": 0,
             "nombreVictoires": 0, "nombrePlaces": 0}).itertuples(index=False, name=None)]
        df = pd.DataFrame(arr, columns=NAMES)
        df["key"] = part.raceKey.to_numpy()
        df["number"] = part.numPmu.to_numpy()
        df["driver name"] = part.driver.map(person).to_numpy()
        df["trainer name"] = part.entraineur.map(person).to_numpy()
        chunks.append(df)
    df = pd.concat(chunks).sort_values(["key", "number"], ignore_index=True)
    rank = {(k, n): i+1 for k, order in races.order.items() for i, n in enumerate(order)}
    df["ranked"] = [rank.get(pair, 0) for pair in zip(df.key, df.number)]
    group = df.groupby("key", sort=False)
    valid = (group.ranked.transform("sum") == 15) & group.number.transform("size").between(6,24)
    if df.duplicated(["key", "number"]).any():
        raise ValueError("Duplicate starters")
    df = df[valid].join(races[["discipline", "year", "quinte", "date"]], on="key")
    df = df.reset_index(drop=True)
    df[NAMES] = matrix(df[NAMES], pd.factorize(df.key)[0])
    df["day"] = pd.to_datetime(df.pop("date"))
    df["expected"] = 1 / df.groupby("key").number.transform("size")
    df["won"] = df.ranked.eq(1).astype(float)
    for role in CONNECTIONS:
        df[role] = earlier(df, role)
    return df, prices[prices.raceKey.isin(df.key)]


def earlier(df, role):
    """Rating from strictly earlier days. A day never sees its own results."""
    keys = [role + " name", "day"]
    daily = df.groupby(keys)[["won", "expected"]].sum()
    before = daily.groupby(level=0).cumsum() - daily
    return rating(before.won, before.expected).reindex(
        pd.MultiIndex.from_frame(df[keys])).to_numpy()


def table(df, role):
    """Ratings as the live forecaster sees them: one frozen table of names."""
    total = df.groupby(role + " name")[["won", "expected"]].sum()
    total = total[total.expected.ge(1) & (total.index != "")]
    return rating(total.won, total.expected).round(4).to_dict()


def frozen(df, year):
    """One test year scored with ratings frozen on 31 December before it."""
    test = df[df.year.eq(year)].copy()
    for role in CONNECTIONS:
        test[role] = test[role + " name"].map(table(df[df.year < year], role)).fillna(0)
    return test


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


def probabilities(df, beta):
    z = df[NAMES].to_numpy() @ beta
    idx, sizes = groups(df)
    z -= np.repeat(np.maximum.reduceat(z, idx), sizes)
    return np.exp(z) / np.repeat(np.add.reduceat(np.exp(z), idx), sizes)


def evaluate(df, beta):
    p = probabilities(df, beta)
    idx, sizes = groups(df)
    stats = []
    ranks = df.ranked.to_numpy()
    for start, n in zip(idx, sizes):
        field = slice(start, start+n)
        r = ranks[field]
        pred = r[np.argsort(-p[field], kind="stable")[:5]]
        stats.append([pred[0] == 1, (pred > 0).sum(), 25/n,
                      -np.log(p[field][r == 1][0]), np.log(n)])
    return np.asarray(stats).reshape(-1, 5)


def replay(df, beta, wins, quinte):
    """Gross return per euro of a win bet on the first pick and one Quinté+ line."""
    p = probabilities(df, beta)
    keys, numbers = df.key.to_numpy(), df.number.to_numpy()
    single, line = [], []
    for start, n in zip(*groups(df)):
        pick = numbers[start:start+n][np.argsort(-p[start:start+n], kind="stable")[:5]]
        key = keys[start]
        if key in wins:
            single.append(wins[key].get(int(pick[0]), 0.))
        if key in quinte:
            line.append(ticket([int(i) for i in pick], quinte[key]))
    return single, line


def train(df, prices):
    models, results = {}, {}
    wins = {k: dict(zip(g.combinaison.astype(int), g.dividendePourUnEuro/100)) for k, g in
            prices[prices.typePari.eq("SIMPLE_GAGNANT")
                   & prices.combinaison.str.fullmatch(r"\d+")].groupby("raceKey")}
    quinte = {k: tiers(g) for k, g in prices[prices.typePari.eq("QUINTE_PLUS")].groupby("raceKey")}
    tests = {y: frozen(df, y) for y in (2023, 2024, 2025, 2026)}
    returns = dict(win=[], quinteWin=[], quinteTicket=[])
    for name, part in df.groupby(np.where(df.discipline.isin(TROT), "trot", "gallop")):
        print(name, len(part), flush=True)
        beta = fit(part[part.year <= 2022])
        for year, season in tests.items():
            season = season[season.discipline.isin(TROT) == (name == "trot")]
            returns["win"] += replay(season, beta, wins, {})[0]
            single, line = replay(season[season.quinte], beta, wins, quinte)
            returns["quinteWin"] += single
            returns["quinteTicket"] += line
            for subset in ("all", "quinte"):
                test = season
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
    return dict(version=2, revision=REV, features=NAMES, models=models, metrics=metrics,
                payout={k: summary(v) for k, v in returns.items()},
                connections={role: table(df, role) for role in CONNECTIONS},
                races=int(df.key.nunique()), runners=len(df))


if __name__ == "__main__":
    model = train(*archive())
    if not model["metrics"].get("2025-quinte"):
        raise ValueError("Missing Quinté+ evaluation")
    Path("model.json").write_text(json.dumps(model, indent=2))
    print("MODEL", json.dumps({k: v for k, v in model.items() if k != "connections"}, allow_nan=False))
