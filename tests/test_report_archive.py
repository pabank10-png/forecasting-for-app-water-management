"""Report packs: copied to GitHub first, removed from Supabase only when GitHub holds the same size."""
import datetime as dt
import sys
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import __main__ as cli, report_archive as ra, store  # noqa: E402

today = dt.date(2026, 12, 7)
files = [{"name": n, "metadata": {"size": s}} for n, s in (
    ("2026-12-07_daily_aaaa1111.zip", 10),   # new, inside the window
    ("2026-12-01_daily_bbbb2222.zip", 11),   # 6 days: kept
    ("2026-11-29_daily_cccc3333.zip", 12),   # 8 days: out, already on GitHub
    ("2026-11-28_daily_dddd4444.zip", 13),   # out, must be downloaded first
    ("2026-11-02_monthly_eeee5555.zip", 14),  # monthly, inside 400 days: kept
    ("notes.txt", 1))]
assert ra.due_for_removal(files, today) == ["2026-11-29_daily_cccc3333.zip", "2026-11-28_daily_dddd4444.zip"]


class FakeReleases:
    def __init__(self, held, fail_put=False):
        self.held, self.fail_put, self.put_names = dict(held), fail_put, []

    def has(self, name, size):
        return self.held.get(name) == size

    def put(self, name, data):
        if self.fail_put:
            raise urllib.error.HTTPError("u", 403, "Forbidden", {}, None)
        self.put_names.append(name)
        self.held[name] = len(data)


calls = []
_saved = (store.enabled, store._storage, ra._storage_raw, ra._token)
store.enabled = lambda: True
ra._token = lambda: "t"
store._storage = lambda method, path, body=None, *a, **k: (calls.append((method, path, body)) or (files if method == "POST" else None))
ra._storage_raw = lambda path: b"x" * 13
try:
    rel = FakeReleases({"2026-11-29_daily_cccc3333.zip": 12})
    out = ra.archive("2026-12-07_daily_aaaa1111.zip", b"y" * 10, today, rel)
    assert rel.put_names == ["2026-12-07_daily_aaaa1111.zip", "2026-11-28_daily_dddd4444.zip"], rel.put_names
    deleted = [b["prefixes"][0] for m, p, b in calls if m == "DELETE"]
    assert sorted(deleted) == ["2026-11-28_daily_dddd4444.zip", "2026-11-29_daily_cccc3333.zip"], deleted
    assert out["kept"] == []

    # a read-only token: the copy fails, nothing is deleted
    calls.clear()
    out = ra.archive("2026-12-07_daily_aaaa1111.zip", b"y" * 10, today, FakeReleases({}, fail_put=True))
    assert not [c for c in calls if c[0] == "DELETE"] and out["removed"] == []

    # a GitHub copy of another size does not count: download and copy again before deleting
    calls.clear()
    rel = FakeReleases({"2026-11-29_daily_cccc3333.zip": 999, "2026-11-28_daily_dddd4444.zip": 13})
    ra._storage_raw = lambda path: b"x" * (12 if "cccc" in path else 13)
    ra.archive(None, None, today, rel)
    assert rel.put_names == ["2026-11-29_daily_cccc3333.zip"], rel.put_names
finally:
    store.enabled, store._storage, ra._storage_raw, ra._token = _saved
print("report archive ok")

# One scheduled run a day (Bangkok): the late GitHub backup at 09:54 ICT no longer repeats the 01:17 run
utc = dt.timezone.utc
assert cli.due_since("daily", dt.datetime(2026, 12, 7, 2, 54, tzinfo=utc)) == dt.datetime(2026, 12, 6, 17, 0, tzinfo=utc)
assert cli.due_since("daily", dt.datetime(2026, 12, 6, 16, 59, tzinfo=utc)) == dt.datetime(2026, 12, 5, 17, 0, tzinfo=utc)
assert cli.due_since("monthly", dt.datetime(2026, 12, 2, 15, 46, tzinfo=utc)) == dt.datetime(2026, 11, 30, 17, 0, tzinfo=utc)
print("due window ok")
