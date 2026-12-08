"""Collect snapshot APIs (latest value only, no history) every 10 minutes and keep every reading.

Each source in sources.json gives only its latest reading per station, so history exists only if we keep it.
For each source whose key is set (environment variable `key_env`):
  mode "rows":      readings go into one file per Bangkok day, `<name>-YYYY-MM-DD.csv.gz`, one row per
                    (station, observation time); a run adds only readings not stored yet.
  mode "reference": the whole answer (e.g. station metadata) is stored as `<name>-YYYY-MM-DD.json.gz`
                    whenever it differs from the newest stored copy, plus `<name>-latest.json.gz`.
Files live in this repo's GitHub Releases, one per month: `snapshots-YYYY-MM` (public data).

    python collect.py --sources sources.json --work DIR [--repo OWNER/NAME] [--dry-run]
--dry-run fetches and writes files into DIR but does not download from or upload to Releases.
Keys never appear in logs or files: URLs are printed with the key replaced by '***'.
"""
import argparse
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import urllib.request

BKK = dt.timezone(dt.timedelta(hours=7))
UA = "WaterIntelligenceCollector/1.0"


def log(*a):
    print(*a, flush=True)


def fetch(url, tries=3, timeout=40):
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001
            last = f"{type(e).__name__}: {getattr(e, 'code', '') or ''}".strip()
            time.sleep(4 * (k + 1))
    raise RuntimeError(last)


def as_rows(body):
    if isinstance(body, list):
        return body
    if isinstance(body, dict):
        for k in ("data", "result", "items"):
            if isinstance(body.get(k), list):
                return body[k]
    raise ValueError("answer is not a list of rows")


def parse_time(s):
    t = dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=BKK)


def cell(v):
    if v is None:
        return ""
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False, separators=(",", ":"))
    return str(v)


class Store:
    """Reads and writes files of the monthly Releases (or only the work folder with dry_run)."""

    def __init__(self, work, repo, dry_run):
        self.work, self.repo, self.dry = work, repo, dry_run
        self.releases = set()
        os.makedirs(work, exist_ok=True)

    def tag(self, day):
        return f"snapshots-{day[:7]}"

    def gh(self, *args, check=True):
        t0 = time.time()
        r = subprocess.run(["gh", *args], capture_output=True, text=True, check=check, timeout=120)
        log(f"  gh {args[0]} {args[1]} {args[-1] if args[1] != 'upload' else os.path.basename(args[3])}: rc={r.returncode} {time.time() - t0:.1f}s")
        return r

    def get(self, day, asset):
        path = os.path.join(self.work, asset)
        if os.path.exists(path) or self.dry:
            return path if os.path.exists(path) else None
        r = self.gh("release", "download", self.tag(day), "-R", self.repo, "-p", asset, "-D", self.work, check=False)
        return path if r.returncode == 0 and os.path.exists(path) else None

    def put(self, day, path):
        if self.dry:
            return
        tag = self.tag(day)
        if tag not in self.releases:
            if self.gh("release", "view", tag, "-R", self.repo, check=False).returncode != 0:
                self.gh("release", "create", tag, "-R", self.repo, "--title", f"Snapshots {day[:7]}", "--notes",
                        "Every 10-minute reading of snapshot APIs (HII telemetry water level, rain, metadata). "
                        "Public data. Made by .github/workflows/wi-snapshots.yml; see collectors/snapshots/README.md.")
            self.releases.add(tag)
        self.gh("release", "upload", tag, path, "--clobber", "-R", self.repo)


def read_csv_gz(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        return rd.fieldnames or [], list(rd)


def write_csv_gz(path, fields, rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    with gzip.GzipFile(path, "wb", mtime=0) as f:
        f.write(buf.getvalue().encode("utf-8"))


def collect_rows(src, body, store, now):
    idf, tf = src["id_field"], src["time_field"]
    oldest = now - dt.timedelta(days=src.get("max_age_days", 2))
    fetched = now.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    by_day, skipped = {}, 0
    for r in as_rows(body):
        try:
            t = parse_time(r[tf])
        except Exception:  # noqa: BLE001
            skipped += 1
            continue
        if t < oldest or r.get(idf) is None:
            skipped += 1  # a station that stopped reporting long ago repeats its last value every time
            continue
        row = {k: cell(v) for k, v in r.items()}
        row["fetched_at"] = fetched
        by_day.setdefault(t.astimezone(BKK).strftime("%Y-%m-%d"), []).append(row)
    added, newest = 0, None
    for day, rows in sorted(by_day.items()):
        asset = f"{src['name']}-{day}.csv.gz"
        path = store.get(day, asset)
        fields, old = read_csv_gz(path) if path else ([], [])
        seen = {(o.get(idf), o.get(tf)) for o in old}
        new = [r for r in rows if (r[idf], r[tf]) not in seen]
        if not new:
            continue
        for r in new:
            fields += [k for k in r if k not in fields]
        if "fetched_at" in fields:  # keep fetched_at last
            fields = [f for f in fields if f != "fetched_at"] + ["fetched_at"]
        allrows = old + new
        allrows.sort(key=lambda o: (o.get(tf, ""), o.get(idf, "")))
        out = os.path.join(store.work, asset)
        write_csv_gz(out, fields, allrows)
        store.put(day, out)
        added += len(new)
        newest = max(newest or "", max(r[tf] for r in new))
    return {"rows": sum(len(v) for v in by_day.values()), "skipped_old": skipped, "added": added, "newest": newest}


def collect_reference(src, body, store, now):
    day = now.astimezone(BKK).strftime("%Y-%m-%d")
    raw = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    latest = f"{src['name']}-latest.json.gz"
    path = store.get(day, latest)
    if path:
        with gzip.open(path, "rb") as f:
            if hashlib.sha256(f.read()).hexdigest() == digest:
                return {"changed": False, "count": len(body) if isinstance(body, list) else None}
    for asset in (f"{src['name']}-{day}.json.gz", latest):
        out = os.path.join(store.work, asset)
        with gzip.GzipFile(out, "wb", mtime=0) as f:
            f.write(raw)
        store.put(day, out)
    return {"changed": True, "count": len(body) if isinstance(body, list) else None}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default=os.path.join(os.path.dirname(__file__), "sources.json"))
    ap.add_argument("--work", required=True)
    ap.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", help="comma-separated source names")
    ap.add_argument("--force", action="store_true", help="ignore every_hours")
    a = ap.parse_args(argv)
    sources = json.load(open(a.sources, encoding="utf-8"))["sources"]
    if a.only:
        sources = [s for s in sources if s["name"] in a.only.split(",")]
    store = Store(a.work, a.repo, a.dry_run)
    now = dt.datetime.now(dt.timezone.utc)
    report, failed = [], 0
    for src in sources:
        key = os.environ.get(src.get("key_env", ""), "") if src.get("key_env") else ""
        if src.get("key_env") and not key:
            report.append((src["name"], "skipped: secret " + src["key_env"] + " not set"))
            continue
        every = src.get("every_hours")
        if every and now.astimezone(BKK).hour % every and not a.force:
            report.append((src["name"], f"skipped: fetched only in hours divisible by {every} (Bangkok)"))
            continue
        url = src["url"].replace("{key}", key)
        t0 = time.time()
        try:
            log(f"{src['name']}: fetching")
            body = fetch(url)
            log(f"{src['name']}: answer in {time.time() - t0:.1f}s")
            res = collect_rows(src, body, store, now) if src["mode"] == "rows" else collect_reference(src, body, store, now)
            report.append((src["name"], json.dumps(res, ensure_ascii=False)))
        except Exception as e:  # noqa: BLE001
            failed += 1
            msg = str(e).replace(key, "***") if key else str(e)
            report.append((src["name"], "FAILED " + msg))
    for name, res in report:
        log(f"{name}: {res}")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write("| source | result |\n| --- | --- |\n" + "".join(f"| {n} | {r} |\n" for n, r in report))
    attempted = sum(1 for _, r in report if not r.startswith("skipped"))
    return 1 if attempted and failed == attempted else 0  # one source failing once is logged, not red


if __name__ == "__main__":
    sys.exit(main())
