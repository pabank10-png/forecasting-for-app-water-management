"""Rolling-origin backtest: refit on data before each origin, forecast `horizon` steps, compare."""
import numpy as np
import pandas as pd

from .metrics import coverage, mae


def run(make_model, df, origins, horizon, future_cols=(), refit_every=1, cache=None, code="", deadline=None,
        chunk=None):
    """make_model() -> new Model. origins: row indices of the first forecast step.

    Returns one row per (origin, step) with actual and P10/P50/P90.

    cache: {origin hash: (p10, p50, p90)} from earlier runs. Each origin's hash covers what its forecast was made
    from (the rows up to the origin with its own inflow hidden, the future columns, the fit start, `code`), so a
    cell whose inputs did not change is taken from the cache and only new or changed origins are computed. The
    actual is always read from `df`, so cells made months ago are scored as soon as their month is recorded.
    The cache of this call (only the cells that were made the normal way) is in `bt.attrs["cache"]`.
    deadline: time.time() after which no model is fitted any more (the last fit is reused, its cells are not
    cached), so a slow model still finishes inside the job time limit.
    chunk: (c, n) computes only the refit blocks b with b % n == c (one share of a first full backtest split over
    n parallel jobs); the other origins give no rows.
    """
    import hashlib
    import time

    cache = cache or {}
    rows, new, model, fitted = [], {}, None, None
    late = 0
    rh = pd.util.hash_pandas_object(df.reset_index(drop=True), index=False).to_numpy()
    fh = (pd.util.hash_pandas_object(df[list(future_cols)].reset_index(drop=True), index=False).to_numpy()
          if future_cols else None)
    run_h, done = hashlib.sha256(f"{code}|{horizon}|{list(future_cols)}".encode()), 0
    for k, i in enumerate(origins):
        run_h.update(rh[done:i].tobytes())  # rows before the origin, as they are now
        done = i
        hist = df.iloc[:i + 1].copy()
        hist.loc[hist.index[-1], "y"] = np.nan
        fit_i = origins[k - k % refit_every]
        if chunk and (k // refit_every) % chunk[1] != chunk[0]:
            continue
        h = run_h.copy()
        h.update(pd.util.hash_pandas_object(hist.iloc[[-1]].reset_index(drop=True), index=False).to_numpy().tobytes())
        h.update(f"|fit{fit_i}|".encode())
        if fh is not None:
            h.update(fh[i:i + horizon].tobytes())
        key = h.hexdigest()[:16]
        if key in cache:
            p10, p50, p90 = cache[key]
            new[key] = (p10, p50, p90)
        else:
            if fitted != fit_i and (model is None or deadline is None or time.time() < deadline):
                model, fitted = make_model().fit(df.iloc[:fit_i]), fit_i
            fut = df.iloc[i:i + horizon][list(future_cols)].reset_index(drop=True) if future_cols else None
            fc = model.predict(hist, horizon, fut)
            p10, p50, p90 = (fc[q].to_numpy(float)[:horizon] for q in ("p10", "p50", "p90"))
            if fitted == fit_i:
                new[key] = (p10, p50, p90)
            else:
                late += 1
        act = df["y"].iloc[i:i + horizon].to_numpy(float)
        for s in range(min(horizon, len(act), len(p50))):
            rows.append({"origin": df["date"].iloc[i] if "date" in df else i, "step": s + 1, "actual": act[s],
                         "p10": p10[s], "p50": p50[s], "p90": p90[s], "h": key})
    bt = pd.DataFrame(rows)
    bt.attrs["cache"] = new
    bt.attrs["reused"] = sum(1 for k in new if k in cache)
    bt.attrs["late"] = late
    return bt


def summary(bt):
    """MAE of P50 and P10–P90 coverage per step."""
    out = []
    for h, b in bt.groupby("step"):
        b = b.dropna(subset=["actual"])
        out.append({"step": h, "n": len(b), "mae": mae(b["actual"], b["p50"]),
                    "coverage_80": coverage(b["actual"], b["p10"], b["p90"])})
    return pd.DataFrame(out)


def yearly_origins(df, first_year, last_year, month=1):
    """Row index of each January (or `month`) from first_year to last_year, for rolling yearly tests."""
    d = pd.to_datetime(df["date"])
    return [i for i in df.index[(d.dt.month == month) & d.dt.year.between(first_year, last_year)]]
