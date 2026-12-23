"""Portable pre-race filter. No prices or result fields as inputs."""
import numpy as np
from .features import NAMES, TROT

COLUMNS = ["field", "chance_overlap", "trot", "flat", "strength_sd", "max_p",
           "top_six_mass", "entropy_gap", "boundary", "experience", "form_sd",
           "age_sd", "incident_rate", "trot_spread"]


def describe(x, discipline, weights):
    x = np.asarray(x, dtype=float)
    n = len(x)
    if x.shape != (n,len(NAMES)) or not 6 <= n <= 24 or not np.isfinite(x).all():
        raise ValueError("Invalid field")
    trot = discipline in TROT
    strength = x @ weights["trot" if trot else "gallop"]
    order = np.argsort(-strength,kind="stable")
    z = strength[order]
    p = np.exp(z-z.max())
    p /= p.sum()
    def col(k):
        return x[:,NAMES.index(k)]
    values = [n,30/n,trot,discipline=="PLAT",z.std(),p[0],p[:6].sum(),
              np.log(n)+p@np.log(p),z[5]-z[6] if n>6 else 0,
              col("experience").mean(),col("form").std(),col("age").std(),
              col("incidents").mean(),float(trot)*z.std()]
    return np.array(values),order[:6]


def decide(values, gate):
    if gate["columns"] != COLUMNS:
        raise ValueError("Feature mismatch")
    normalized = (np.asarray(values)-gate["mean"])/gate["scale"]
    score = float(gate["intercept"] + normalized @ gate["beta"])
    if not np.isfinite(score):
        raise ValueError("Nonfinite score")
    return score,score>=gate["cutoff"]
