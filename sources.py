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
                        print("STATE",race["statut"], race["categorieStatut"],race["heureDepart"], list(runners[0].get("dernierRapportDirect", {})))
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
    import pyarrow.parquet as pq
    for table in ("courses","participants","rapports"):
        url = f"https://huggingface.co/datasets/annaelmoussa/horse-racing-france/resolve/{info['sha']}/data/parquet/{table}-0000.parquet"
        urllib.request.urlretrieve(url, "sample.parquet")
        data = pq.ParquetFile("sample.parquet")
        print("SCHEMA",table,data.schema_arrow.names)
        row = next(data.iter_batches(batch_size=1)).to_pylist()[0]
        print("TYPES", {k:str(v)[:60] for k,v in row.items() if k in ('ordreArrivee','statut','date','musique','typePari','pari','dernierRapportDirect','discipline')})
