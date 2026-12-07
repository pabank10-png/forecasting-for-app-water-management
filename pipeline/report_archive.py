"""Long-term home of the HQ report packs (user, 7 Dec 2026): Supabase Storage keeps only the recent ones, a
copy of every pack goes to a Release of the private website repo (admin-only reports never go to this public
repo). Supabase Free gives 1 GB of Storage; at about 11 MB a pack the bucket would have filled by the end of
December 2026.

  keep in Supabase   daily packs KEEP_DAILY_DAYS days, monthly packs KEEP_MONTHLY_DAYS days (the HQ list)
  keep on GitHub     every pack, Release forecast-reports-YYYY-MM of ARCHIVE_REPO (asset = the file name)

A pack is deleted from Supabase only when the Release holds an asset with the same name and size. A new pack is
copied from the runner (no Supabase egress); packs from before this change are downloaded from Storage, at most
BACKLOG_MB a run. Needs DATA_REPO_TOKEN with Contents: Read and write on ARCHIVE_REPO; with a read-only token
nothing is copied and nothing is deleted. Never fails the run, and never prints file contents (public logs).
"""
import datetime as dt
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request

from pipeline import store

ARCHIVE_REPO = "pabank10-png/flood-intelligence"
KEEP_DAILY_DAYS = 7
KEEP_MONTHLY_DAYS = 400
BACKLOG_MB = 120
NAME = re.compile(r"^(20\d\d-\d\d)-\d\d_(daily|monthly)_[0-9a-f-]{1,36}\.zip$")


def _token():
    return (os.environ.get("REPORT_ARCHIVE_TOKEN") or "").strip()


def _gh(method, url, body=None, data=None, ctype="application/json"):
    headers = {"Authorization": f"Bearer {_token()}", "Accept": "application/vnd.github+json",
               "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "forecast-report-archive"}
    if body is not None:
        data = json.dumps(body).encode()
    if data is not None:
        headers["Content-Type"] = ctype
    if not url.startswith("https://"):
        url = f"https://api.github.com/repos/{ARCHIVE_REPO}/{url}"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    with urllib.request.urlopen(req, timeout=300) as r:
        raw = r.read()
        return json.loads(raw) if raw else None


class Releases:
    """Assets of the monthly Releases, looked up and created as needed."""

    def __init__(self):
        self.cache = {}

    def get(self, month, create=False):
        if month in self.cache:
            return self.cache[month]
        tag = f"forecast-reports-{month}"
        try:
            rel = _gh("GET", f"releases/tags/{tag}")
        except urllib.error.HTTPError as e:
            if e.code != 404 or not create:
                raise
            rel = _gh("POST", "releases", {"tag_name": tag, "name": f"Forecast report packs {month}",
                                           "body": "Excel report packs of the forecast runs (Forecast HQ), "
                                                   "copied by forecasting-for-app-water-management.",
                                           "draft": False, "prerelease": False})
        assets = {}
        page = 1
        while True:
            got = _gh("GET", f"releases/{rel['id']}/assets?per_page=100&page={page}") or []
            assets.update({a["name"]: a["size"] for a in got if a.get("state", "uploaded") == "uploaded"})
            if len(got) < 100:
                break
            page += 1
        self.cache[month] = (rel, assets)
        return self.cache[month]

    def has(self, name, size):
        m = NAME.match(name)
        try:
            return m is not None and self.get(m.group(1))[1].get(name) == size
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            raise

    def put(self, name, data):
        m = NAME.match(name)
        if m is None:
            raise ValueError(f"not a report pack name: {name}")
        rel, assets = self.get(m.group(1), create=True)
        if assets.get(name) == len(data):
            return
        if name in assets:  # a broken earlier upload: replace it
            old = next(a for a in _gh("GET", f"releases/{rel['id']}/assets?per_page=100") if a["name"] == name)
            _gh("DELETE", f"releases/assets/{old['id']}")
        upload = rel["upload_url"].split("{")[0] + "?" + urllib.parse.urlencode({"name": name})
        got = _gh("POST", upload, data=data, ctype="application/zip")
        if got.get("size") != len(data):
            raise RuntimeError(f"{name}: GitHub stored {got.get('size')} of {len(data)} bytes")
        assets[name] = len(data)


def _storage_raw(path):
    base, key = store._cfg()
    headers = {"apikey": key}
    if not key.startswith("sb_secret_"):
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(f"{base}/storage/v1/{path}", headers=headers)
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def due_for_removal(files, today):
    """Names of the packs older than their Supabase window."""
    out = []
    for f in files:
        m = NAME.match(f.get("name", ""))
        if not m:
            continue
        keep = KEEP_DAILY_DAYS if m.group(2) == "daily" else KEEP_MONTHLY_DAYS
        if f["name"][:10] < (today - dt.timedelta(days=keep)).isoformat():
            out.append(f["name"])
    return out


def archive(new_name=None, new_data=None, today=None, releases=None):
    """Copy the new pack and older ones to GitHub, then drop the out-of-window packs from Supabase.
    Returns {"copied": [...], "removed": [...], "kept": [...]}; never raises."""
    out = {"copied": [], "removed": [], "kept": []}
    if not store.enabled():
        return out
    if not _token():
        print("[report archive] no REPORT_ARCHIVE_TOKEN: reports stay in Supabase", flush=True)
        return out
    today = today or dt.date.today()
    rel = releases or Releases()
    try:
        if new_name and new_data is not None:
            rel.put(new_name, new_data)
            out["copied"].append(new_name)
        files = store._storage("POST", f"object/list/{store.REPORT_BUCKET}", {"prefix": "", "limit": 1000}) or []
        sizes = {f["name"]: (f.get("metadata") or {}).get("size") for f in files}
        budget = BACKLOG_MB * 1024 * 1024
        for name in sorted(due_for_removal(files, today)):
            size = sizes.get(name)
            if not rel.has(name, size):
                if size is None or size > budget:
                    out["kept"].append(name)
                    continue
                data = _storage_raw(f"object/{store.REPORT_BUCKET}/{urllib.parse.quote(name)}")
                if len(data) != size:
                    out["kept"].append(name)
                    continue
                rel.put(name, data)
                budget -= size
                out["copied"].append(name)
            store._storage("DELETE", f"object/{store.REPORT_BUCKET}", {"prefixes": [name]})
            out["removed"].append(name)
    except urllib.error.HTTPError as e:
        hint = " (DATA_REPO_TOKEN needs Contents: Read and write on flood-intelligence)" if e.code in (401, 403, 404) else ""
        print(f"[report archive] GitHub HTTP {e.code}{hint}; nothing more removed", flush=True)
    except Exception as e:  # noqa: BLE001 - the run must not fail over its report
        print(f"[report archive] stopped: {type(e).__name__}: {str(e)[:200]}", flush=True)
    print(f"[report archive] copied {len(out['copied'])}, removed from Supabase {len(out['removed'])}, "
          f"left for a later run {len(out['kept'])}", flush=True)
    return out
