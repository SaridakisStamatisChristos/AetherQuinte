"""Check feed compatibility without printing race records."""
import datetime as dt
import json
import urllib.request
from zoneinfo import ZoneInfo


def get(url):
    with urllib.request.urlopen(url, timeout=15) as stream:
        return json.load(stream)


def inspect():
    date = dt.datetime.now(ZoneInfo("Europe/Paris")).strftime("%d%m%Y")
    print(date)
    for service in ("offline", "online"):
        base = f"https://{service}.turfinfo.api.pmu.fr/rest/client/7/programme/{date}"
        try:
            meetings = get(base)["programme"]["reunions"]
            print(service, len(meetings))
            for meeting in meetings:
                for race in meeting["courses"]:
                    kinds = [p["typePari"] for p in race["paris"]]
                    if any("QUINTE" in p for p in kinds):
                        print(kinds, list(race))
                        path = f"/R{meeting['numOfficiel']}/C{race['numOrdre']}"
                        runners = get(base + path + "/participants")["participants"]
                        print(len(runners), list(runners[0]), runners[0]["statut"])
                        return
        except Exception as exc:
            print(service, exc)


if __name__ == "__main__":
    inspect()
    try:
        info = get("https://huggingface.co/api/datasets/annaelmoussa/horse-racing-france")
        print(info["sha"], [x["rfilename"] for x in info["siblings"]][:23])
        for table in info["cardData"].get("dataset_info", []):
            print(table["config_name"], [f["name"] for f in table["features"]])
    except Exception as exc:
        print(exc)
