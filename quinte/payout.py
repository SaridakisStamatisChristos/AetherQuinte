"""Settle one ordered Quinté+ line against the published dividends."""


def tiers(rows):
    """(label, runners, gross return per euro) for one race."""
    return [(r.libelle, tuple(map(int, r.combinaison.split("-"))), r.dividendePourUnEuro/100)
            for r in rows.itertuples() if not r.libelle.startswith("Remboursement")]


def ticket(pick, prices):
    """Highest single tier hit. A line never collects two tiers."""
    best = 0.
    for label, runners, gross in prices:
        hit = list(runners) == list(pick) if label.startswith("Ordre") else set(runners) <= set(pick)
        if hit:
            best = max(best, gross)
    return best


def summary(gross):
    """Net return on stakes, and the same without the single luckiest race."""
    rest = sorted(gross)[:-1]
    return dict(races=len(gross), roi=round(sum(gross)/len(gross)-1, 5),
                roiWithoutBest=round(sum(rest)/len(rest)-1, 5),
                paid=sum(g > 0 for g in gross))
