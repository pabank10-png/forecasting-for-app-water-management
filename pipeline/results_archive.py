"""Monthly move of old forecast results out of Supabase into the private website repo (user, 7 Dec 2026).

Supabase Free has a 500 MB database and the other tables already use about 270 MB. A forecast run adds about
0.4 MB (forecast_values ~1,500 rows + the run summary), about 150 MB a year, so the results cannot stay there.

  keep in Supabase   runs requested in the current and the previous month (Bangkok time), plus the newest
                     finished monthly run and the newest finished run (daily runs and HQ read those)
  move to GitHub     every older run, one file a month: apps/web/public/hq/archive/forecast_results_YYYY-MM.zip
                     of ARCHIVE_REPO, with apps/web/public/hq/archive/index.json listing the files.
                     The website deploys them; functions/hq/_middleware.ts opens /hq/ to signed-in admins only,
                     and the HQ report button (📦) lists and downloads them.

Each zip holds values.csv (one row per run, task, model, site and step) and runs.jsonl (the run rows with their
summary). A month that is already in the repo is merged, never overwritten with less. Runs are deleted from
Supabase (steps and values go with them, on delete cascade) only after the commit landed and its zip, read back
from GitHub, holds every moved run with all its values. Needs ARCHIVE_TOKEN = DATA_REPO_TOKEN with
Contents: Read and write on ARCHIVE_REPO; without it nothing moves. Never fails the run and never prints values.
"""
import base64
import csv
import datetime as dt
import io
import json
import os
import urllib.error
import urllib.request
import zipfile

from pipeline import store

ARCHIVE_REPO = "pabank10-png/flood-intelligence"
BRANCH = "main"
FOLDER = "apps/web/public/hq/archive"
KEEP_MONTHS = 2  # the current month and the one before it
BANGKOK = dt.timezone(dt.timedelta(hours=7))
RUN_COLS = "id,kind,trigger,status,stage,models,requested_at,started_at,finished_at,github_run_id,github_url,message,summary"
VALUE_COLS = ["task", "model", "site", "step", "target_date", "p10", "p50", "p90"]
CSV_COLS = ["run_id", "run_kind", "run_finished_at"] + VALUE_COLS
PAGE = 1000
README = """ผลพยากรณ์ที่ย้ายออกจาก Supabase (Water Intelligence)

values.csv   ผลพยากรณ์ทุกรอบในเดือนนี้ 1 แถว = รอบ × โจทย์ × โมเดล × อ่าง × ขั้น (step)
             run_finished_at เป็นเวลา UTC, p10/p50/p90 หน่วยเดียวกับหน้า HQ
             (โจทย์ 1 ล้าน ลบ.ม./เดือน, โจทย์ 1B ล้าน ลบ.ม./วัน)
runs.jsonl   ข้อมูลของแต่ละรอบ (ชนิด, เวลา, ลิงก์ GitHub, summary ที่หน้า HQ ใช้)
"""


def _token():
    return (os.environ.get("ARCHIVE_TOKEN") or "").strip()


def _gh(method, path, body=None):
    url = path if path.startswith("https://") else f"https://api.github.com/repos/{ARCHIVE_REPO}/{path}"
    headers = {"Authorization": f"Bearer {_token()}", "Accept": "application/vnd.github+json",
               "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "forecast-results-archive"}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as r:
        raw = r.read()
        return json.loads(raw) if raw else None


def _gh_file(path):
    """Bytes of a file on BRANCH, or None when it is not there."""
    try:
        meta = _gh("GET", f"contents/{path}?ref={BRANCH}")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise
    blob = _gh("GET", f"git/blobs/{meta['sha']}")
    return base64.b64decode(blob["content"])


def month_of(ts):
    return dt.datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(BANGKOK).strftime("%Y-%m")


def first_kept_month(now=None):
    local = (now or dt.datetime.now(dt.timezone.utc)).astimezone(BANGKOK)
    y, m = local.year, local.month - (KEEP_MONTHS - 1)
    while m < 1:
        y, m = y - 1, m + 12
    return f"{y:04d}-{m:02d}"


def due(runs, now=None):
    """{month: [run, ...]} of the runs to move: older than the kept months, not active, not one HQ still reads."""
    keep = set()
    done = sorted((r for r in runs if r.get("status") == "done" and r.get("finished_at")),
                  key=lambda r: r["finished_at"], reverse=True)
    if done:
        keep.add(done[0]["id"])
    monthly = [r for r in done if r.get("kind") == "monthly"]
    if monthly:
        keep.add(monthly[0]["id"])
    cut = first_kept_month(now)
    out = {}
    for r in runs:
        if r["id"] in keep or r.get("status") in ("queued", "running") or not r.get("requested_at"):
            continue
        month = month_of(r["requested_at"])
        if month < cut:
            out.setdefault(month, []).append(r)
    return out


def _values(run_id):
    rows, offset = [], 0
    while True:
        got = store.select("forecast_values", f"select={','.join(VALUE_COLS)}&run_id=eq.{run_id}"
                                              f"&order=task,model,site,step&limit={PAGE}&offset={offset}")
        rows += got
        if len(got) < PAGE:
            return rows
        offset += PAGE


def _read_zip(data):
    """(runs by id, values rows by run id) of an archive zip."""
    runs, values = {}, {}
    if not data:
        return runs, values
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for line in z.read("runs.jsonl").decode().splitlines():
            if line.strip():
                r = json.loads(line)
                runs[r["id"]] = r
        for row in csv.DictReader(io.StringIO(z.read("values.csv").decode("utf-8-sig"))):
            values.setdefault(row["run_id"], []).append(row)
    return runs, values


def build_zip(runs, values):
    """runs: {id: run row}, values: {run id: [value rows]} -> zip bytes (same input gives the same bytes)."""
    order = sorted(runs.values(), key=lambda r: (r.get("requested_at") or "", r["id"]))
    text = io.StringIO()
    w = csv.DictWriter(text, CSV_COLS, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    for r in order:
        for v in values.get(r["id"], []):
            w.writerow({**v, "run_id": r["id"], "run_kind": r.get("kind"), "run_finished_at": r.get("finished_at")})
    buf = io.BytesIO()
    stamp = (2026, 1, 1, 0, 0, 0)
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, body in (("README.txt", README), ("values.csv", "﻿" + text.getvalue()),
                           ("runs.jsonl", "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                                                  for r in order))):
            z.writestr(zipfile.ZipInfo(name, stamp), body.encode(), zipfile.ZIP_DEFLATED)
    return buf.getvalue()


def _commit(files, message):
    """One commit on BRANCH with {path: bytes}; returns the commit sha."""
    ref = _gh("GET", f"git/ref/heads/{BRANCH}")
    parent = ref["object"]["sha"]
    base_tree = _gh("GET", f"git/commits/{parent}")["tree"]["sha"]
    tree = []
    for path, data in files.items():
        blob = _gh("POST", "git/blobs", {"content": base64.b64encode(data).decode(), "encoding": "base64"})
        tree.append({"path": path, "mode": "100644", "type": "blob", "sha": blob["sha"]})
    new_tree = _gh("POST", "git/trees", {"base_tree": base_tree, "tree": tree})["sha"]
    commit = _gh("POST", "git/commits", {"message": message, "tree": new_tree, "parents": [parent]})["sha"]
    _gh("PATCH", f"git/refs/heads/{BRANCH}", {"sha": commit, "force": False})
    return commit


def move_month(month, moving):
    """Put the month's runs on GitHub (merged with what is there), check them, then delete them from Supabase.
    Returns the number of runs deleted."""
    full = {}
    for r in moving:
        row = store.select("forecast_runs", f"select={RUN_COLS}&id=eq.{r['id']}")
        if row:
            full[r["id"]] = row[0]
    vals = {rid: _values(rid) for rid in full}
    path = f"{FOLDER}/forecast_results_{month}.zip"
    old_runs, old_vals = _read_zip(_gh_file(path))
    runs = {**old_runs, **full}
    values = {**old_vals, **{k: v for k, v in vals.items()}}
    data = build_zip(runs, values)
    index_path = f"{FOLDER}/index.json"
    raw = _gh_file(index_path)
    index = json.loads(raw) if raw else {"files": []}
    index["files"] = [f for f in index.get("files", []) if f.get("month") != month] + [{
        "month": month, "file": f"forecast_results_{month}.zip", "bytes": len(data), "runs": len(runs),
        "values": sum(len(v) for v in values.values())}]
    index["files"].sort(key=lambda f: f["month"], reverse=True)
    index["note"] = "Written by forecasting-for-app-water-management pipeline/results_archive.py"
    _commit({path: data, index_path: (json.dumps(index, ensure_ascii=False, indent=1) + "\n").encode()},
            f"Forecast results {month}: moved out of Supabase ({len(full)} runs)")
    back_runs, back_vals = _read_zip(_gh_file(path))
    gone = [rid for rid in full if rid in back_runs and len(back_vals.get(rid, [])) == len(vals[rid])]
    if len(gone) != len(full):
        print(f"[results archive] {month}: GitHub copy incomplete, nothing deleted", flush=True)
        return 0
    for i in range(0, len(gone), 20):
        store._request("DELETE", f"forecast_runs?id=in.({','.join(gone[i:i + 20])})", prefer="return=minimal")
    print(f"[results archive] {month}: {len(gone)} runs moved, {len(data) // 1024} KB", flush=True)
    return len(gone)


def archive(now=None):
    """Move every due month. Returns {month: runs deleted}; never raises."""
    out = {}
    if not store.enabled():
        return out
    if not _token():
        print("[results archive] no ARCHIVE_TOKEN: results stay in Supabase", flush=True)
        return out
    try:
        runs = store.select("forecast_runs", "select=id,kind,status,requested_at,finished_at&order=requested_at.asc")
        for month, moving in sorted(due(runs, now).items()):
            out[month] = move_month(month, moving)
    except urllib.error.HTTPError as e:
        hint = " (DATA_REPO_TOKEN needs Contents: Read and write on flood-intelligence)" if e.code in (401, 403, 404) else ""
        print(f"[results archive] GitHub HTTP {e.code}{hint}; nothing more moved", flush=True)
    except Exception as e:  # noqa: BLE001 - the run must not fail over the archive
        print(f"[results archive] stopped: {type(e).__name__}: {str(e)[:200]}", flush=True)
    return out
