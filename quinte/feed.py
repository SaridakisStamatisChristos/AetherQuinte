"""Read only the programme and its designated Quinté+ fields."""
from datetime import datetime
import json
import time
from urllib.error import URLError
from urllib.request import urlopen
from zoneinfo import ZoneInfo

PARIS = ZoneInfo("Europe/Paris")


def fetch(url):
    for delay in (1, 3, 0):
        try:
            with urlopen(url, timeout=15) as response:
                return json.loads(response.read(8_000_000))
        except (URLError, TimeoutError, ValueError):
            if not delay:
                raise
            time.sleep(delay)


def cards(day, service="offline", get=fetch):
    base = f"https://{service}.turfinfo.api.pmu.fr/rest/client/7/programme/{day:%d%m%Y}"
    meetings = get(base)["programme"]["reunions"]
    for meeting in meetings:
        for race in meeting["courses"]:
            if not any(p.get("typePari") in {"QUINTE_PLUS", "E_QUINTE_PLUS"}
                       for p in race.get("paris", [])):
                continue
            start = datetime.fromtimestamp(race["heureDepart"]/1000, PARIS)
            if start.date() != day:
                raise ValueError("Programme date mismatch")
            code = f"R{int(meeting['numOfficiel'])}/C{int(race['numOrdre'])}"
            yield dict(id=f"{day}-{code}", code=code, start=start.isoformat(),
                       venue=meeting["hippodrome"]["libelleCourt"], service=service,
                       distance=int(race["distance"]), discipline=race["discipline"],
                       race=race, url=f"{base}/{code}/participants")


def programme(day, get=fetch):
    for service in ("offline", "online"):
        try:
            found = list(cards(day, service, get))
            if found:
                return found
        except (OSError, KeyError, ValueError, TypeError) as exc:
            print("Programme unavailable", service, type(exc).__name__)
    raise RuntimeError(f"No verified Quinté+ for {day}")
