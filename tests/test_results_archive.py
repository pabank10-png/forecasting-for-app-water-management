"""Report packs keep the newest daily and 12 monthly; old forecast results move to the private repo before they
leave Supabase; one scheduled run a day."""
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import __main__ as cli, results_archive as ra, store  # noqa: E402

utc = dt.timezone.utc

# --- report packs
names = [f"2026-12-0{d}_daily_{d}aaa.zip" for d in range(1, 8)] + \
        [f"2025-{m:02d}-02_monthly_{m:02d}bb.zip" for m in range(1, 13)] + \
        ["2026-11-02_monthly_11cc.zip", "2026-12-02_monthly_12cc.zip", "notes.txt"]
stale = store.stale_reports(names, "2026-12-07_daily_7aaa.zip")
assert "2026-12-07_daily_7aaa.zip" not in stale and "notes.txt" not in stale
assert sorted(n for n in names if "_daily_" in n and n not in stale) == ["2026-12-07_daily_7aaa.zip"]
kept_monthly = sorted(n for n in names if "_monthly_" in n and n not in stale)
assert len(kept_monthly) == 12 and "2025-01-02_monthly_01bb.zip" in stale and "2025-02-02_monthly_02bb.zip" in stale
assert "2026-12-02_monthly_12cc.zip" in kept_monthly
print("report packs ok")

# --- which runs move
now = dt.datetime(2026, 12, 7, 3, 0, tzinfo=utc)
assert ra.first_kept_month(now) == "2026-11"
assert ra.first_kept_month(dt.datetime(2027, 1, 1, 0, 0, tzinfo=utc)) == "2026-12"
assert ra.month_of("2026-10-31T17:30:00+00:00") == "2026-11"  # 00:30 Bangkok on 1 Nov
runs = [
    {"id": "a", "kind": "monthly", "status": "done", "requested_at": "2026-10-02T01:00:00+00:00", "finished_at": "2026-10-02T03:00:00+00:00"},
    {"id": "b", "kind": "daily", "status": "done", "requested_at": "2026-10-20T18:00:00+00:00", "finished_at": "2026-10-20T19:00:00+00:00"},
    {"id": "c", "kind": "daily", "status": "failed", "requested_at": "2026-09-30T16:00:00+00:00", "finished_at": None},
    {"id": "d", "kind": "daily", "status": "done", "requested_at": "2026-10-31T17:30:00+00:00", "finished_at": "2026-10-31T19:00:00+00:00"},
    {"id": "e", "kind": "daily", "status": "done", "requested_at": "2026-12-06T18:00:00+00:00", "finished_at": "2026-12-06T19:00:00+00:00"},
    {"id": "f", "kind": "daily", "status": "running", "requested_at": "2026-09-01T00:00:00+00:00", "finished_at": None},
]
got = ra.due(runs, now)
# a: newest finished monthly run, kept; d: November in Bangkok; e: newest; f: still running
assert {m: [r["id"] for r in rs] for m, rs in got.items()} == {"2026-10": ["b"], "2026-09": ["c"]}, got
print("results due ok")

# --- zip round trip, merge, verification before delete
vals = {"b": [{"task": "t1", "model": "m", "site": "PS", "step": s, "target_date": "2026-11-01",
               "p10": 1.0, "p50": 2.0, "p90": 3.5} for s in range(1, 4)]}
zipped = ra.build_zip({"b": {"id": "b", "kind": "daily", "requested_at": "x", "finished_at": "y", "summary": {"k": "ไทย"}}}, vals)
assert zipped == ra.build_zip({"b": {"id": "b", "kind": "daily", "requested_at": "x", "finished_at": "y", "summary": {"k": "ไทย"}}}, vals)
back_runs, back_vals = ra._read_zip(zipped)
assert back_runs["b"]["summary"] == {"k": "ไทย"} and len(back_vals["b"]) == 3 and back_vals["b"][2]["p90"] == "3.5"


class Fake:
    """GitHub repo files and Supabase rows in memory."""

    def __init__(self, broken=False):
        self.files, self.deleted, self.commits, self.broken = {}, [], [], broken
        self.files[f"{ra.FOLDER}/forecast_results_2026-10.zip"] = ra.build_zip(
            {"z": {"id": "z", "kind": "daily", "requested_at": "2026-10-01T00:00:00+00:00"}},
            {"z": [{"task": "t", "model": "m", "site": "S", "step": 1, "target_date": "d", "p10": 1, "p50": 1, "p90": 1}]})

    def select(self, table, query):
        if table == "forecast_runs":
            return [{"id": "b", "kind": "daily", "status": "done", "requested_at": "2026-10-20T18:00:00+00:00"}]
        offset = int(query.split("offset=")[1])
        return vals["b"][offset:offset + ra.PAGE]

    def request(self, method, path, body=None, prefer=None):
        assert method == "DELETE"
        self.deleted.append(path)

    def gh_file(self, path):
        data = self.files.get(path)
        if self.broken and data and path.endswith(".zip") and self.commits:
            return ra.build_zip({}, {})
        return data

    def commit(self, files, message):
        self.commits.append(message)
        self.files.update(files)


for broken in (False, True):
    f = Fake(broken)
    store.select, store._request, ra._gh_file, ra._commit = f.select, f.request, f.gh_file, f.commit
    n = ra.move_month("2026-10", [{"id": "b"}])
    assert len(f.commits) == 1
    if broken:
        assert n == 0 and not f.deleted
    else:
        assert n == 1 and f.deleted == ["forecast_runs?id=in.(b)"]
        r, v = ra._read_zip(f.files[f"{ra.FOLDER}/forecast_results_2026-10.zip"])
        assert set(r) == {"b", "z"} and len(v["b"]) == 3 and len(v["z"]) == 1  # merged, nothing lost
        index = __import__("json").loads(f.files[f"{ra.FOLDER}/index.json"])
        assert index["files"][0]["month"] == "2026-10" and index["files"][0]["runs"] == 2
print("results archive ok")

# --- one scheduled run a day / month (Bangkok)
assert cli.due_since("daily", dt.datetime(2026, 12, 7, 2, 54, tzinfo=utc)) == dt.datetime(2026, 12, 6, 17, 0, tzinfo=utc)
assert cli.due_since("daily", dt.datetime(2026, 12, 6, 16, 59, tzinfo=utc)) == dt.datetime(2026, 12, 5, 17, 0, tzinfo=utc)
assert cli.due_since("monthly", dt.datetime(2026, 12, 2, 15, 46, tzinfo=utc)) == dt.datetime(2026, 11, 30, 17, 0, tzinfo=utc)
print("due window ok")
