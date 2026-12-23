"""Merge verified snapshots into a rolling ledger. Never reconstruct a missed forecast."""
import json
from datetime import datetime, timedelta
from pathlib import Path

from .feed import PARIS, fetch, programme
from .forecast import forecast, settle


def update(history, model, clock=lambda: datetime.now(PARIS), get=fetch):
    today = clock().date()
    entries = {item["id"]: item for item in history
               if item["start"][:10] >= str(today-timedelta(days=365))}
    pending = {datetime.fromisoformat(item["start"]).date() for item in entries.values()
               if "evaluation" not in item}
    issues = []
    for day in sorted({today} | {d for d in pending if 0 < (today-d).days <= 3}):
        try:
            cards = programme(day, get)
        except RuntimeError as exc:
            issues.append(str(exc))
            continue
        for card in cards:
            key = card["id"]
            try:
                now = clock()
                if now >= datetime.fromisoformat(card["start"]):
                    if key in entries:
                        settle(entries[key], card)
                    continue
                field = get(card["url"])["participants"]
                snapshot = forecast(card, field, model, clock())
                old = entries.get(key)
                if old and ("evaluation" in old or now >= datetime.fromisoformat(old["start"])):
                    continue
                entries[key] = snapshot
                print("Forecast", key, len(snapshot["rows"]), "blend", snapshot["blend"])
            except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
                print("Rejected", key, type(exc).__name__, str(exc)[:100])
                issues.append(f"{key} refresh failed")
    return dict(updated=clock().isoformat(), issues=issues,
                history=sorted(entries.values(), key=lambda e:e["start"], reverse=True),
                metrics=model["metrics"], training=model["races"], payout=model["payout"])


if __name__ == "__main__":
    path = Path("web/data.json")
    previous = json.loads(path.read_text())["history"] if path.exists() else []
    result = update(previous, json.loads(Path("model.json").read_text()))
    print("Snapshots", len(result["history"]), "issues", result["issues"])
    if result["issues"]:
        print("::warning::Incomplete refresh. Check feed status.")
    path.write_text(json.dumps(result, allow_nan=False, separators=(",",":")))
