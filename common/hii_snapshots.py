"""HII telemetry kept every 10 minutes by .github/workflows/wi-snapshots.yml, as hourly tables for the models.

The files are public assets of this repo's Releases `snapshots-YYYY-MM` (collectors/snapshots/README.md):
hii-waterlevel-YYYY-MM-DD.csv.gz, hii-rain-hourly-..., hii-rain-daily-..., hii-metadata-latest.json.gz.
They start on 8 Dec 2026, so they add the newest hours and finer rain to the existing hourly history
(task2_river_hourly/fetch_*), not years of training data.

    from common.hii_snapshots import hourly_level, hourly_rain, metadata
    lv = hourly_level("2026-12-08", "2026-12-09", stations=[115, 117, 118])  # station_id, hour, level_last, level_max, n
    rn = hourly_rain("2026-12-08", "2026-12-09")                              # station_id, hour, rain_mm, n

    python -m common.hii_snapshots 2026-12-08 2026-12-08     # prints a short summary
Bangkok hours, labelled by their start (14:00 = 14:00-14:59). Days with no file are skipped.
"""
from __future__ import annotations

import datetime as dt
import gzip
import io
import json
import sys
import urllib.error
import urllib.request

import pandas as pd

REPO = "pabank10-png/forecasting-for-app-water-management"
URL = "https://github.com/{repo}/releases/download/snapshots-{month}/{asset}"


def _get(asset: str, month: str) -> bytes | None:
    try:
        with urllib.request.urlopen(URL.format(repo=REPO, month=month, asset=asset), timeout=60) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def _days(start, end):
    d, e = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    while d <= e:
        yield d
        d += dt.timedelta(days=1)


def raw(source: str, start, end) -> pd.DataFrame:
    """Every stored reading of one source (hii-waterlevel, hii-rain-hourly, hii-rain-daily) between two days."""
    parts = []
    for d in _days(start, end):
        blob = _get(f"{source}-{d.isoformat()}.csv.gz", d.strftime("%Y-%m"))
        if blob:
            parts.append(pd.read_csv(io.BytesIO(gzip.decompress(blob))))
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True).rename(columns={"tele_station_id": "station_id"})
    tcol = "waterlevel_datetime" if "waterlevel_datetime" in df else "rainfall_datetime"
    df["time"] = pd.to_datetime(df[tcol], utc=True).dt.tz_convert("Asia/Bangkok").dt.tz_localize(None)
    return df.drop_duplicates(["station_id", "time"]).sort_values(["station_id", "time"])


def hourly_level(start, end, stations=None) -> pd.DataFrame:
    df = raw("hii-waterlevel", start, end)
    if df.empty:
        return df
    if stations is not None:
        df = df[df.station_id.isin(stations)]
    df["hour"] = df.time.dt.floor("h")
    g = df.groupby(["station_id", "hour"])
    return g.agg(level_last=("waterlevel_msl", "last"), level_max=("waterlevel_msl", "max"),
                 discharge_last=("discharge", "last"), n=("waterlevel_msl", "size")).reset_index()


def hourly_rain(start, end, stations=None) -> pd.DataFrame:
    """Rain per hour from the running 'today' total of mid=97 (differences between readings; a drop = a new day).

    Readings after a gap still count in full in the hour they arrive, so `n` (readings in the hour, 6 = complete)
    tells how much to trust an hour."""
    df = raw("hii-rain-daily", start, end)
    if df.empty:
        return df
    if stations is not None:
        df = df[df.station_id.isin(stations)]
    df = df.sort_values(["station_id", "time"])
    v = df.rainfall_value.astype(float)
    prev = v.groupby(df.station_id).shift()
    # rise = rain since the last reading; a drop = the running total restarted, so the new value is all new rain;
    # a station's first reading has nothing to compare with and counts 0
    df["inc"] = (v - prev).where(v >= prev, v).where(prev.notna(), 0.0).fillna(0.0)
    df["hour"] = (df.time - pd.Timedelta(seconds=1)).dt.floor("h")  # a 15:00 reading closes 14:00-15:00
    return df.groupby(["station_id", "hour"]).agg(rain_mm=("inc", "sum"), n=("inc", "size")).reset_index()


def metadata() -> list[dict]:
    """Station metadata (mid=105): id, tele_station_oldcode, names, lat/long, banks, ground_level."""
    month = dt.date.today().strftime("%Y-%m")
    blob = _get("hii-metadata-latest.json.gz", month)
    return json.loads(gzip.decompress(blob)) if blob else []


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else dt.date.today().isoformat()
    b = sys.argv[2] if len(sys.argv) > 2 else a
    lv, rn = hourly_level(a, b), hourly_rain(a, b)
    print("level:", len(lv), "station-hours,", lv.station_id.nunique() if len(lv) else 0, "stations")
    print("rain:", len(rn), "station-hours, max hour", rn.rain_mm.max() if len(rn) else None, "mm")
