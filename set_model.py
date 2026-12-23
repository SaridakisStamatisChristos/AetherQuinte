"""Conditional five-set likelihood, exact enumeration and within-set ordering."""
from functools import lru_cache
from itertools import combinations
from math import comb

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from joint import decode

NAMES = ("place", "rank", "win", "place_trot", "rank_trot", "win_trot",
         "place_squared", "rank_squared", "win_squared", "place_pair",
         "form_pair", "draw_pair", "age_pair", "rest_pair", "same_trainer",
         "same_trainer_trot", "place_pair_trot")


@lru_cache(maxsize=19)
def sets(n):
    if not 6 <= n <= 24:
        raise ValueError("Invalid field size")
    idx = np.array(list(combinations(range(n),5)), dtype=np.int16)
    mask = np.zeros((len(idx), n), dtype=np.float64)
    mask[np.arange(len(idx))[:,None],idx] = 1.
    idx.flags.writeable = mask.flags.writeable = False
    return idx, mask


def features(signals, context, trainers, trot):
    """Interaction terms are symmetric in the selected horses."""
    idx, mask = sets(len(signals))
    if signals.shape != (len(signals),9) or context.shape != (len(signals),4):
        raise ValueError("Feature alignment error")
    out = np.empty((len(idx),len(NAMES)), dtype=np.float32)
    out[:,:9] = mask @ signals
    z = np.column_stack((signals[:,0],context))
    z = (z-z.mean(axis=0))/z.std(axis=0).clip(min=.05)
    # Twice the sum over unordered pairs = square of sum minus sum of squares.
    out[:,9:14] = ((mask@z)**2 - mask@(z*z)) / 4.
    shared = np.zeros(len(idx))
    for label in np.unique(trainers):
        if label >= 0 and np.count_nonzero(trainers==label)>1:
            count = mask[:,trainers==label].sum(axis=1)
            shared += count*(count-1)/2
    out[:,14] = shared
    out[:,15] = shared*(float(trot)-.5)
    out[:,16] = out[:,9]*(float(trot)-.5)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite set predictors")
    return out


def loss(beta, matrix, starts, observed, ridge):
    """Negative log likelihood and gradient, stable within each race."""
    value = ridge * (beta@beta)/2 - observed@beta
    grad = ridge * beta - observed
    # Limit temporary storage even when the archive has millions of sets.
    for begin in range(0,len(starts),256):
        offset = starts[begin]
        stop = starts[begin+256] if begin+256<len(starts) else len(matrix)
        at = starts[begin:begin+256]-offset
        lengths = np.diff(np.r_[at,stop-offset])
        x = matrix[offset:stop]
        logits = (x @ beta.astype(x.dtype)).astype(float)
        maxima = np.maximum.reduceat(logits,at)
        w = np.exp(logits - np.repeat(maxima,lengths))
        total = np.add.reduceat(w,at)
        value += (np.log(total)+maxima).sum()
        probs = (w/np.repeat(total,lengths)).astype(x.dtype)
        grad += x.T@probs
    return value, grad


def fit(cards, ranks):
    counts = [comb(len(c[0]),5) for c in cards]
    starts = np.cumsum(counts)-counts
    matrix = np.empty((sum(counts),len(NAMES)), dtype=np.float32)
    observed = np.zeros(len(NAMES))
    for i,(card,truth) in enumerate(zip(cards,ranks,strict=True)):
        block = features(*card)
        selected = np.flatnonzero(truth>0)
        if len(selected)!=5:
            raise ValueError("Invalid top five")
        idx, _ = sets(len(truth))
        match = np.flatnonzero((idx==selected).all(axis=1)).item()
        observed += block[match]
        matrix[starts[i]:starts[i]+len(block)] = block
    print("Fitting",len(cards),"fields and",len(matrix),"sets",flush=True)
    opt = minimize(loss,np.zeros(len(NAMES)),args=(matrix,starts,observed,60.),
                   method="L-BFGS-B",jac=True,options={"ftol":1e-10,"maxiter":200})
    if not opt.success:
        raise RuntimeError(opt.message)
    print("Iterations",opt.nit,"penalized NLL",opt.fun,flush=True)
    return opt.x


def predict(card, beta, stages):
    scores = features(*card) @ beta
    idx, _ = sets(len(card[0]))
    best = int(scores.argmax())
    order, _ = decode(card[0] @ stages.T,idx[best])
    return order, float(np.exp(scores[best]-logsumexp(scores)))
