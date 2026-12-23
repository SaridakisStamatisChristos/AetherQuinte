"""Shared feature contract for archive rows and pre-race cards."""
import math
import re

import numpy as np

START = re.compile(r"[0-9DATRC]")
YEAR = re.compile(r"\(\d{2,4}\)")
NAMES = ["latest", "last three", "form", "wins", "incidents", "trend",
         "experience", "age", "age squared", "draw", "career wins", "career starts"]
TROT = {"ATTELE", "MONTE"}


def features(music, age, draw, starts, wins):
    # PMU writes results newest first, with parenthesized season markers.
    history = START.findall(YEAR.sub("", str(music or "").upper()))[:8]
    values = [1 / int(x) if x in "123456789" else 0 for x in history]
    n = len(values)
    last = (sum(values[:3]) + .25) / (min(n, 3) + 1)
    form = (sum(values) + .5) / (n + 2)
    a = (age or 5) / 5
    return [values[0] if n else .25, last, form, history.count("1") / (n+2),
            sum(c.isalpha() for c in history) / (n+2), last-form, n/8,
            a, a*a, (draw or 8)/16, ((wins or 0)+1)/((starts or 0)+10),
            math.log1p(starts or 0)/5]


def matrix(rows):
    x = np.asarray(rows, dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite features")
    return x.clip(-4, 4)
