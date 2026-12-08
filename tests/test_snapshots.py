"""collectors/snapshots/collect.py: rows are kept once per (station, time), old rows skipped, reference stored on change."""
import datetime as dt
import gzip
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "collectors", "snapshots"))
import collect  # noqa: E402

SRC = {"name": "t-wl", "mode": "rows", "id_field": "tele_station_id", "time_field": "waterlevel_datetime", "max_age_days": 2}


def rows(path):
    return collect.read_csv_gz(path)[1]


def test_rows():
    now = dt.datetime(2026, 12, 8, 6, 20, tzinfo=dt.timezone.utc)  # 13:20 Bangkok
    with tempfile.TemporaryDirectory() as d:
        st = collect.Store(d, "", True)
        b1 = [{"tele_station_id": 116, "waterlevel_datetime": "2026-12-08T13:10:00+07:00", "waterlevel_msl": 10.28, "discharge": None},
              {"tele_station_id": 113, "waterlevel_datetime": "2023-10-24T07:50:00+07:00", "waterlevel_msl": 9.14, "discharge": None},
              {"tele_station_id": 117, "waterlevel_datetime": "2026-12-07T23:50:00+07:00", "waterlevel_msl": 1.0, "discharge": 3.5}]
        r = collect.collect_rows(SRC, b1, st, now)
        assert r["added"] == 2 and r["skipped_old"] == 1, r
        # same answer again: nothing new; one new time for 116: one row added
        assert collect.collect_rows(SRC, b1, st, now)["added"] == 0
        b2 = [dict(b1[0], waterlevel_datetime="2026-12-08T13:20:00+07:00", waterlevel_msl=10.3)]
        assert collect.collect_rows(SRC, {"data": b2}, st, now)["added"] == 1
        today = rows(os.path.join(d, "t-wl-2026-12-08.csv.gz"))
        assert [x["waterlevel_msl"] for x in today] == ["10.28", "10.3"], today
        assert today[0]["discharge"] == "" and today[0]["fetched_at"] == "2026-12-08T06:20:00Z"
        yday = rows(os.path.join(d, "t-wl-2026-12-07.csv.gz"))
        assert len(yday) == 1 and yday[0]["discharge"] == "3.5"


def test_reference():
    now = dt.datetime(2026, 12, 8, 6, 20, tzinfo=dt.timezone.utc)
    src = {"name": "t-meta", "mode": "reference"}
    with tempfile.TemporaryDirectory() as d:
        st = collect.Store(d, "", True)
        meta = [{"id": 116, "tele_station_name": {"th": "ชุมชนประแส"}}]
        assert collect.collect_reference(src, meta, st, now)["changed"] is True
        assert collect.collect_reference(src, meta, st, now)["changed"] is False
        with gzip.open(os.path.join(d, "t-meta-2026-12-08.json.gz"), "rt", encoding="utf-8") as f:
            assert json.load(f)[0]["tele_station_name"]["th"] == "ชุมชนประแส"


def test_skips_without_key_and_hides_key():
    with tempfile.TemporaryDirectory() as d:
        cfg = os.path.join(d, "s.json")
        json.dump({"sources": [dict(SRC, url="http://127.0.0.1:9/x?eid={key}", key_env="T_KEY_UNSET"),
                               dict(SRC, name="t2", url="http://127.0.0.1:9/x?eid={key}", key_env="T_KEY_SET")]}, open(cfg, "w"))
        os.environ["T_KEY_SET"] = "SECRETVALUE"
        collect.fetch.__defaults__ = (1, 2)
        import io, contextlib
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = collect.main(["--sources", cfg, "--work", d, "--dry-run"])
        text = out.getvalue()
        assert code == 1 and "SECRETVALUE" not in text and "not set" in text and "FAILED" in text, text


if __name__ == "__main__":
    test_rows(); test_reference(); test_skips_without_key_and_hides_key(); print("ok")
