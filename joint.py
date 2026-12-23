"""Five-stage conditional likelihood with exact most-likely prefix decoding."""
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import json

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from challenger import ensemble, prepare, archive, groups, TROT, assess, picks

SOURCES = ("place", "order", "win")


def temporal_models(d, x, directory):
    # Reuse the locked v2 recipe. Fit calibration inputs on data ending one year earlier.
    directory.mkdir(exist_ok=True, parents=True)
    ensemble(d, x, directory, cutoff=2021)


def design(frame, x, directory):
    """Scores centered within races. Signed interactions allow subtype differences."""
    raw = np.column_stack([
        lgb.Booster(model_file=str(directory / (name+".txt"))).predict(
            x, raw_score=True, num_threads=5) for name in SOURCES])
    starts, sizes = groups(frame)
    if not frame.key.is_monotonic_increasing:
        raise ValueError("Noncontiguous fields")
    centered = raw - np.repeat(np.add.reduceat(raw, starts, axis=0)/sizes[:,None], sizes, axis=0)
    trot = frame.discipline.isin(TROT).to_numpy()[:,None]
    return np.column_stack([centered, centered*(trot-.5), centered**2])


def fit_stages(frame, predictors):
    """Maximize the observed five-place joint likelihood with ridge regularization."""
    labels = frame.ranked.to_numpy()
    keys = frame.key.to_numpy()
    params = []
    for stage in range(1,6):
        alive = (labels == 0) | (labels >= stage)
        x = predictors[alive]
        y = (labels[alive] == stage).astype(float)
        k = keys[alive]
        starts = np.r_[0, np.flatnonzero(k[1:] != k[:-1])+1]
        sizes = np.diff(np.r_[starts, len(k)])
        if not np.all(np.add.reduceat(y, starts) == 1):
            raise ValueError("Missing or repeated finisher")
        def objective(b):
            logits = x @ b
            logits -= np.repeat(np.maximum.reduceat(logits, starts), sizes)
            w = np.exp(logits)
            total = np.add.reduceat(w, starts)
            p = w/np.repeat(total, sizes)
            return np.log(total).sum()-logits@y+10*(b@b), x.T@(p-y)+20*b

        result = minimize(objective, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True)
        if not result.success:
            raise RuntimeError(result.message)
        params.append(result.x)
    return np.array(params)


def log_probability(logits, order):
    """Log probability of one specified ordered prefix under the full field."""
    remaining = np.ones(len(logits), dtype=bool)
    value = 0.
    for j,i in enumerate(order):
        if not 0 <= i < len(remaining) or not remaining[i]:
            raise ValueError("Invalid runner")
        value += logits[i,j] - logsumexp(logits[remaining,j])
        remaining[i] = False
    return float(value)


@lru_cache(maxsize=20)
def lattice(n):
    """For each subset store its possible last entrants and predecessor indices."""
    prev = {(): 0}
    layers = []
    for j in range(1,6):
        subsets = list(combinations(range(n), j))
        parent = [[prev[s[:i]+s[i+1:]] for i in range(j)] for s in subsets]
        layers.append((np.array(subsets), np.array(parent)))
        prev = dict(zip(subsets,range(len(subsets))))
    return layers


def decode(logits, candidates=None):
    """Exact MAP. Denominators always include all remaining runners."""
    a = np.asarray(logits, dtype=float)
    if a.ndim != 2 or a.shape[1] != 5 or not 5 <= len(a) <= 24 or not np.isfinite(a).all():
        raise ValueError("Invalid stage logits")
    allowed = np.arange(len(a)) if candidates is None else np.asarray(candidates, dtype=int)
    if (len(allowed)<5 or len(set(allowed))!=len(allowed) or min(allowed)<0
            or max(allowed)>=len(a)):
        raise ValueError("Invalid candidate indices")
    best = np.zeros(1)
    paths = np.zeros(1, dtype=np.int64)
    previous = np.empty((1,0), dtype=int)
    for stage,(entrant,parent) in enumerate(lattice(len(allowed))):
        # Mask taken runners directly to avoid catastrophic subtraction.
        scores = np.broadcast_to(a[:,stage], (len(previous),len(a))).copy()
        scores[np.arange(len(previous))[:,None], previous] = -np.inf
        normalizer = np.logaddexp.reduce(scores, axis=1)
        current = allowed[entrant]
        options = (best-normalizer)[parent]+a[current, stage]
        codes = paths[parent]*len(a)+current
        best = options.max(axis=1)
        paths = np.where(options == best[:,None], codes, 2**60).min(axis=1)
        previous = current
    code = int(paths[best==best.max()].min())
    order = []
    for _ in range(5):
        code, index = divmod(code,len(a))
        order.append(index)
    return order[::-1], float(best.max())


def score_card(frame, logits):
    """Produce one primary list and a secondary fixed-membership diagnostic."""
    numbers = frame.number.to_numpy()
    prior = picks(frame,"selection","sequence")
    subset = [int(np.flatnonzero(numbers == i)[0]) for i in prior]
    sequence, score = decode(logits)
    fixed, _ = decode(logits, subset)
    actual = frame[frame.ranked.gt(0)].sort_values("ranked").number.astype(int).tolist()
    record = {}
    for name, order in [("v2",subset), ("joint",sequence), ("fixed",fixed)]:
        pick = numbers[order].tolist()
        metrics = assess(actual,pick)
        metrics["correctSlots"] = sum(i==j for i,j in zip(actual,pick))
        metrics["prefix"] = next((i for i,(a,b) in enumerate(zip(actual,pick)) if a!=b),5)
        record[name] = metrics
    record["modeProbability"] = float(np.exp(score))
    return record


def evaluate(d, x, scored, dev, final):
    val = d.year.eq(2022)
    holdout = d.year.between(2023,2026) & d.quinte
    if not scored[["key","number","ranked"]].equals(
            d.loc[holdout,["key","number","ranked"]].reset_index(drop=True)):
        raise ValueError("Unpaired test frames")
    b = fit_stages(d[val],design(d[val],x[val],dev))
    logits = design(scored,x[holdout],final) @ b.T
    results = {}
    for key, frame in scored.groupby("key",sort=False):
        results[key] = score_card(frame,logits[frame.index])
    return results, b


def summarize(results):
    reference = json.loads(Path("benchmarks/field-ranker.json").read_text())
    out = {}
    for year in ("2023","2024","2025","2026","total"):
        subset = [r for key,r in results.items() if year=="total" or key.startswith(year)]
        row = dict(races=len(subset))
        for mode in ("v2","joint","fixed"):
            scores = [r[mode] for r in subset]
            row[mode] = dict(anyOrder=sum(s["anyOrder"] for s in scores),
                             exact=sum(s["exact"] for s in scores),
                             winners=sum(s["winner"] for s in scores),
                             meanHits=round(float(np.mean([s["hits"] for s in scores])),5),
                             slots=sum(s["correctSlots"] for s in scores),
                             prefixes=[sum(s["prefix"]>=n for s in scores) for n in range(1,6)])
        old = reference["results"][year]
        if len(subset)!=old["races"] or any(row["v2"][k]!=old["challenger"][k]
                                             for k in ("winners","exact","anyOrder","meanHits")):
            raise ValueError("v2 failed to reproduce")
        out[year]=row
    matches={m:[k for k,r in results.items() if r[m]["anyOrder"]] for m in ("joint","v2","fixed")}
    if matches["v2"]!=reference["matches"]["challenger"] or matches["fixed"]!=matches["v2"]:
        raise ValueError("Incorrect field reproduction")
    return dict(results=out, anyOrderKeys=matches,
                exactKeys=[k for k,r in results.items() if r["joint"]["exact"]],
                expectedExactUnderModel=sum(r["modeProbability"] for r in results.values()))


def report(d,x,scored,dev,final):
    results, beta = evaluate(d,x,scored,dev,final)
    summary = summarize(results)
    for name,obj in [("joint-report",summary),("joint-paired",results),("coefficients",beta.tolist())]:
        (final/(name+".json")).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary,allow_nan=False))


if __name__=="__main__":
    dev = Path("cache/calibration")
    final = Path("cache/joint")
    final.mkdir(exist_ok=True, parents=True)
    data = archive().reset_index(drop=True)
    features = prepare(data)
    temporal_models(data,features,dev)
    test = ensemble(data,features,final)
    report(data,features,test,dev,final)
