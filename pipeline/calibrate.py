"""P10/P90 of the Task 1B daily forecasts, calibrated on each model's own backtest (user, 2026-12-23).

Most daily models gave a P10-P90 range that was too narrow (LSTM held 73% of the actuals at DK and 67% at NPL
instead of 80%), so the gate dropped them although their P50 beat the Baseline by about 25%.

Conformalized quantile regression, one correction per side, reservoir and day ahead:
    lo = the 90% point of (P10 - actual) over past forecasts   -> new P10 = P10 - lo
    hi = the 90% point of (actual - P90) over past forecasts   -> new P90 = P90 + hi
The P50 never changes, so neither does the MAE. A correction can also be negative (range too wide).

The backtest is corrected month by month with only the forecasts whose outcome was known before that month, so
its coverage is what the correction would really have given. The live forecast uses the whole backtest.
Limit: the backtest runs on observed rain, so live ranges (forecast rain) may still be a little too narrow.
"""
import numpy as np
import pandas as pd

from . import plan

SIDE = 0.90         # each side holds 90% of the actuals, so P10-P90 holds 80%
MIN_ORIGINS = 73    # about a year of origins (one every 5 days) before the first correction


def _q(s):
    """Finite-sample conformal quantile: the ceil((n + 1) * SIDE)-th smallest value."""
    s = np.sort(s)
    return float(s[min(len(s), int(np.ceil((len(s) + 1) * SIDE))) - 1])


def _shift(p10, p50, p90, lo, hi):
    """Corrected (P10, P90), kept around the P50 and not below zero."""
    return max(0.0, min(p10 - lo, p50)), max(p90 + hi, p50)


def backtest(bt):
    """(corrected bt, live correction {'lo': {step: x}, 'hi': {step: x}, 'n': origins}, score fields), or None when
    the backtest is too short. bt is the JSON form: 'key' = 'YYYY-MM-DD|step', actual, p10, p50, p90."""
    if not bt or not bt.get("key"):
        return None
    origin, step = zip(*(k.split("|") for k in bt["key"]))
    b = pd.DataFrame({"origin": pd.to_datetime(list(origin)), "step": [int(s) for s in step],
                      **{q: np.array(bt[q], dtype=float) for q in ("actual", "p10", "p50", "p90")}})
    # the origin date is the first forecast day, so the outcome of a step is known the day after origin + step - 1
    b["known"] = b["origin"] + pd.to_timedelta(b["step"], unit="D")
    b["month"] = b["origin"].dt.to_period("M").dt.start_time
    p10, p90 = b["p10"].to_numpy(copy=True), b["p90"].to_numpy(copy=True)
    done = np.zeros(len(b), bool)
    live = {"lo": {}, "hi": {}}
    for s, g in b.groupby("step"):
        ok = g.dropna(subset=["actual", "p10", "p50", "p90"])
        if len(ok) <= MIN_ORIGINS:
            return None
        s_lo, s_hi = (ok["p10"] - ok["actual"]).to_numpy(), (ok["actual"] - ok["p90"]).to_numpy()
        live["lo"][str(s)], live["hi"][str(s)] = round(_q(s_lo), 4), round(_q(s_hi), 4)
        for month, rows in ok.groupby("month"):
            past = (ok["known"] <= month).to_numpy()
            if past.sum() < MIN_ORIGINS:
                continue
            lo, hi = _q(s_lo[past]), _q(s_hi[past])
            for i in rows.index:
                p10[i], p90[i] = _shift(b.at[i, "p10"], b.at[i, "p50"], b.at[i, "p90"], lo, hi)
            done[rows.index] = True
    if not done.any():
        return None
    live["n"] = int(b.loc[b["actual"].notna(), "origin"].nunique())
    act = b["actual"].to_numpy()
    held = (act >= p10) & (act <= p90)
    keep = lambda v: [None if np.isnan(x) else round(float(x), 4) for x in v]
    score = {"coverage": float(held[done].mean()), "cover_origins": int(b.loc[done, "origin"].nunique())}
    return {**bt, "p10": keep(p10), "p90": keep(p90)}, live, score


def rows(fc, cal):
    """Forecast rows with the live correction of a model at a reservoir."""
    out = []
    for r in fc or []:
        lo, hi = cal["lo"].get(str(r["step"])), cal["hi"].get(str(r["step"]))
        if lo is not None and hi is not None and None not in (r["p10"], r["p50"], r["p90"]):
            a, z = _shift(r["p10"], r["p50"], r["p90"], lo, hi)
            r = {**r, "p10": round(a, 4), "p90": round(z, 4)}
        out.append(r)
    return out


def apply(results, previous=None):
    """Correct every Task 1B model in place. Monthly runs learn the corrections from this run's backtests; daily runs
    pass the latest monthly ones (previous). Returns {model: {site: correction}} to keep in the summary.
    A forecast reused from an earlier run is already corrected ('calibrated') and is left alone."""
    cals = {}
    for name, r in results.items():
        if r["task"] != plan.T1B:
            continue
        for site, s in r["sites"].items():
            if previous is None:
                got = backtest(s.get("bt"))
                if got is None:
                    continue
                s["bt"], cal, score = got
                s["score"] = {**s["score"], "coverage_raw": s["score"]["coverage"], **score}
            else:
                cal = (previous.get(name) or {}).get(site)
                if not cal:
                    continue
            cals.setdefault(name, {})[site] = cal
            if s.get("calibrated"):
                continue
            for f in ("forecast", "forecast_switch"):
                if s.get(f):
                    s[f] = rows(s[f], cal)
            if s.get("by_source"):
                s["by_source"] = {k: rows(v, cal) for k, v in s["by_source"].items()}
            s["calibrated"] = True
    return cals
