"""Shared feature contract for archive rows and pre-race cards."""
import math
import re

import numpy as np

YEAR = re.compile(r"\(\d{2,4}\)")
# Each start is one result code and one discipline letter: 1a, Da, 0p, Th.
# The archive before late 2025 drops the parentheses, so (21)2m arrives as 212m.
START = re.compile(r"(?:\d\d)?([0-9DATR])([A-Z])")
NAMES = ["latest", "last three", "form", "wins", "incidents", "trend",
         "experience", "age", "age squared", "draw", "career wins", "career starts",
         "career places", "earnings per start", "career earnings", "driver", "trainer"]
TROT = {"ATTELE", "MONTE"}
PRIOR = 10


def results(music):
    """Result codes of the latest eight starts, newest first."""
    return [code for code, _ in START.findall(YEAR.sub("", str(music or "").upper()))][:8]


def person(name):
    """The feed spaces initials inconsistently: A. BARRIER and A.BARRIER."""
    return "".join(str(name or "").upper().split())


def rating(wins, expected):
    """Log ratio of wins to field-size expectation, shrunk towards zero."""
    return np.log((wins + PRIOR) / (expected + PRIOR))


def features(music, age, draw, starts, wins, places=0, earnings=None, driver=0, trainer=0):
    history = results(music)
    values = [1 / int(x) if x in "123456789" else 0 for x in history]
    n = len(values)
    last = (sum(values[:3]) + .25) / (min(n, 3) + 1)
    form = (sum(values) + .5) / (n + 2)
    a = (age or 5) / 5
    starts = starts or 0
    # Unknown earnings stay missing. The matrix fills them with the field mean.
    euros = math.nan if earnings is None or math.isnan(earnings) else max(earnings, 0) / 100
    return [values[0] if n else .25, last, form, history.count("1") / (n+2),
            sum(c.isalpha() for c in history) / (n+2), last-form, n/8,
            a, a*a, (draw or 8)/16, ((wins or 0)+1)/(starts+10),
            math.log1p(starts)/5, ((places or 0)+2)/(starts+6),
            math.log1p(euros/(starts+3))/5, math.log1p(euros)/5, driver, trainer]


def matrix(rows, races=None):
    """Stack rows, filling missing earnings with the mean of the same race."""
    x = np.array(rows, dtype=float)
    races = np.zeros(len(x), dtype=int) if races is None else np.asarray(races)
    for j in (NAMES.index("earnings per start"), NAMES.index("career earnings")):
        gap = np.isnan(x[:, j])
        if gap.any():
            known = np.bincount(races, ~gap)
            total = np.bincount(races, np.where(gap, 0, x[:, j]))
            x[gap, j] = (total / np.maximum(known, 1))[races[gap]]
    if not np.isfinite(x).all():
        raise ValueError("Non-finite features")
    return x.clip(-4, 4)
