"""What each model would read for each site, as a hash. A daily run compares it with the last finished run and
reruns only the (model, site) pairs whose inputs changed; the others keep the previous forecast."""
import datetime as dt
import hashlib
from pathlib import Path

import pandas as pd

from common.data import daily_soil, data_dir

from . import data_prep, plan


def _hash(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else str(p).encode())
    return h.hexdigest()[:16]


def _rows(path, key, value):
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    return df[df[key] == value].to_csv(index=False).encode()


def site_inputs(task, site, rain_model, today=None):
    d = data_dir()
    if task == plan.T1:
        return _hash(_rows(d / "lag.csv", "reservoir", site))
    # daily soil moisture is merged into every daily frame, so a newly fetched soil series reruns the site too
    parts = [(d / f"daily_{site}.csv").read_bytes(), daily_soil(site).to_csv(index=False).encode()]
    if rain_model:
        rain = data_prep.station_rain(data_prep.DAMS[site][2])
        # forecast rain changes with every model cycle: a rain model reruns at least once a day
        parts += [rain.to_csv().encode(), (today or dt.date.today()).isoformat()]
    return _hash(*parts)


ROOT = Path(__file__).resolve().parent.parent


def code(model):
    """Hash of the model's own code and the shared helpers, so a code change on main also triggers a rerun"""
    files = sorted((ROOT / plan.folder(model)).rglob("*.py")) + sorted((ROOT / "common").rglob("*.py"))
    return _hash(*(f.relative_to(ROOT).as_posix().encode() + f.read_bytes() for f in files), plan.kwargs(model))


def _common_used(files):
    """common/*.py files the given files import, followed through common itself."""
    import re
    seen, todo = set(), list(files)
    while todo:
        text = todo.pop().read_text(encoding="utf-8", errors="ignore")
        names = re.findall(r"^\s*from (?:common)?\.(\w+) import", text, re.M)
        groups = re.findall(r"^\s*from (?:common|\.) import \(([^)]*)\)", text, re.M)
        groups += re.findall(r"^\s*from (?:common|\.) import ([\w ,]+)$", text, re.M)
        for grp in groups:
            names += [n.split()[0] for n in grp.split(",") if n.strip()]
        for n in names:
            f = ROOT / "common" / f"{n}.py"
            if f.exists() and f not in seen:
                seen.add(f)
                todo.append(f)
    return sorted(seen)


def backtest_code(model):
    """Hash of the model's code and only the common helpers it imports (Task 2 work in common/ does not throw away
    the Task 1 backtest cells), plus the backtest itself."""
    own = sorted((ROOT / plan.folder(model)).rglob("*.py"))
    files = own + _common_used(own + [ROOT / "common" / "backtest.py"]) + [ROOT / "common" / "backtest.py"]
    files = sorted(set(files))
    return _hash(*(f.relative_to(ROOT).as_posix().encode() + f.read_bytes() for f in files), plan.kwargs(model))


def all_inputs(models):
    """{model: {site: hash}}"""
    out = {}
    for m in models:
        task, c = m.split("/")[0], code(m)
        out[m] = {s: _hash(site_inputs(task, s, m in plan.RAIN_MODELS), c) for s in plan.sites(m)}
    return out
