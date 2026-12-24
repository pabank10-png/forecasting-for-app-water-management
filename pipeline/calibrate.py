"""P10/P90 of the forecasts, calibrated on each model's own backtest (user, 2026-12-23: 1-7 days and monthly).

Many models gave a P10-P90 range that was too narrow (daily LSTM held 73% of the actuals at DK and 67% at NPL,
monthly LightGBM about 53%, instead of 80%).

Conformalized quantile regression, one correction per side, reservoir and step ahead:
    lo = the 90% point of (P10 - actual) over past forecasts   -> new P10 = P10 - lo
    hi = the 90% point of (actual - P90) over past forecasts   -> new P90 = P90 + hi
The P50 never changes, so neither does the MAE. A correction can also be negative (range too wide).

The backtest is corrected month by month with only the forecasts whose outcome was known before that month, so
its coverage is what the correction would really have given. The live forecast uses the whole backtest.
Limit: the daily backtest runs on observed rain, so live ranges (forecast rain) may still be a little too narrow.

Task 1B (about 800 origins): every model is corrected.
Task 1 (about 130 origins, with neighbouring steps pooled to steady the correction): a model is corrected only where
that lowered the interval score of its backtest. The best monthly models already held about 80%, and correcting them
anyway made them slightly worse (KY TimesFM 78% -> 71%).
"""
import numpy as np
import pandas as pd

from . import plan

SIDE = 0.90  # each side holds 90% of the actuals, so P10-P90 holds 80%
# origins needed before the first correction: a year of 1B origins (one every 5 days), 4 years of Task 1 months
MIN_ORIGINS = {plan.T1B: 73, plan.T1: 48}
POOL = {plan.T1B: 0, plan.T1: 1}  # Task 1: a step also learns from the steps next to it
ONLY_IF_BETTER = {plan.T1}
KEEP = 0.5  # backtest 2017-2026: same coverage and interval score as no limit, and P90 = P50 almost never happens


def _q(s):
    """Finite-sample conformal quantile: the ceil((n + 1) * SIDE)-th smallest value."""
    s = np.sort(s)
    return float(s[min(len(s), int(np.ceil((len(s) + 1) * SIDE))) - 1])


def _shift(p10, p50, p90, lo, hi):
    """Corrected (P10, P90), kept around the P50 and not below zero. A side is narrowed by at most KEEP of its own
    width: one amount for the whole year took all of a dry-season range (PS, Dec 2026: P90 = P50)."""
    lo, hi = max(lo, -KEEP * max(p50 - p10, 0.0)), max(hi, -KEEP * max(p90 - p50, 0.0))
    return max(0.0, min(p10 - lo, p50)), max(p90 + hi, p50)


def interval_score(act, p10, p90):
    """Mean width of P10-P90 plus 10 x the distance of the actuals outside it (lower = better 80% range)."""
    return float(np.mean((p90 - p10) + 10 * np.maximum(p10 - act, 0) + 10 * np.maximum(act - p90, 0)))


def backtest(bt, task=plan.T1B):
    """(corrected bt, live correction {'lo': {step: x}, 'hi': {step: x}, 'n': origins}, score fields), or None when
    the backtest is too short, or (Task 1) when the correction does not make the range better.
    bt is the JSON form: 'key' = 'YYYY-MM-DD|step', actual, p10, p50, p90."""
    if not bt or not bt.get("key"):
        return None
    least, pool = MIN_ORIGINS[task], POOL[task]
    origin, step = zip(*(k.split("|") for k in bt["key"]))
    b = pd.DataFrame({"origin": pd.to_datetime(list(origin)), "step": [int(s) for s in step],
                      **{q: np.array(bt[q], dtype=float) for q in ("actual", "p10", "p50", "p90")}})
    if task == plan.T1:
        # the origin is the last day of a finished month and step s is the month s months later
        month = b["origin"].dt.to_period("M")
        b["now"] = month.dt.to_timestamp() + pd.offsets.MonthBegin(1)
        b["known"] = [(m + s + 1).start_time for m, s in zip(month, b["step"])]
    else:
        # the origin is the first forecast day, so the outcome of a step is known the day after origin + step - 1
        b["now"] = b["origin"].dt.to_period("M").dt.start_time
        b["known"] = b["origin"] + pd.to_timedelta(b["step"], unit="D")
    ok = b.dropna(subset=["actual", "p10", "p50", "p90"])
    act, p10, p90 = (b[q].to_numpy(copy=True) for q in ("actual", "p10", "p90"))
    done = np.zeros(len(b), bool)
    live = {"lo": {}, "hi": {}}
    for s, g in ok.groupby("step"):
        near = ok[(ok["step"] - s).abs() <= pool]
        if g["origin"].nunique() <= least:
            return None
        s_lo, s_hi = (near["p10"] - near["actual"]).to_numpy(), (near["actual"] - near["p90"]).to_numpy()
        live["lo"][str(s)], live["hi"][str(s)] = round(_q(s_lo), 4), round(_q(s_hi), 4)
        for now, rows_ in g.groupby("now"):
            past = (near["known"] <= now).to_numpy()
            if near.loc[past, "origin"].nunique() < least:
                continue
            lo, hi = _q(s_lo[past]), _q(s_hi[past])
            for i in rows_.index:
                p10[i], p90[i] = _shift(b.at[i, "p10"], b.at[i, "p50"], b.at[i, "p90"], lo, hi)
            done[rows_.index] = True
    if not done.any():
        return None
    if task in ONLY_IF_BETTER:
        raw = interval_score(act[done], b["p10"].to_numpy()[done], b["p90"].to_numpy()[done])
        if interval_score(act[done], p10[done], p90[done]) >= raw:
            return None
    live["n"] = int(b.loc[b["actual"].notna(), "origin"].nunique())
    if task == plan.T1:  # the score of Task 1 counts the first months only
        from .runner import M_STEPS_SCORED
        done &= (b["step"] <= M_STEPS_SCORED).to_numpy()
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


def _first_steps(bt12, bt):
    """The rows of the 12-month backtest that the short one ('bt', scored steps) holds."""
    want = set(bt["key"])
    at = [i for i, k in enumerate(bt12["key"]) if k in want]
    return {q: [v[i] for i in at] for q, v in bt12.items()}


def apply(results, previous=None):
    """Correct the models in place. Monthly runs learn the corrections from this run's backtests; daily runs
    pass the latest monthly ones (previous). Returns {model: {site: correction}} to keep in the summary.
    A forecast reused from an earlier run is already corrected ('calibrated') and is left alone. Task 1 keeps the
    uncorrected rows in 'raw', which the '+sum' models add up (their sum gets a correction of its own)."""
    cals = {}
    for name, r in results.items():
        for site, s in r["sites"].items():
            if previous is None:
                full = "bt12" if r["task"] == plan.T1 else "bt"
                got = backtest(s.get(full), r["task"]) if s.get("score") else None
                if got is None:
                    continue
                new, cal, score = got
                if full == "bt12":
                    s["bt12"] = new
                    s["bt"] = _first_steps(new, s["bt"])
                else:
                    s["bt"] = new
                s["score"] = {**s["score"], "coverage_raw": s["score"]["coverage"], **score}
            else:
                cal = (previous.get(name) or {}).get(site)
                if not cal:
                    continue
            cals.setdefault(name, {})[site] = cal
            if s.get("calibrated"):
                continue
            if r["task"] == plan.T1:
                s["raw"] = s["forecast"]
            for f in ("forecast", "forecast_switch"):
                if s.get(f):
                    s[f] = rows(s[f], cal)
            if s.get("by_source"):
                s["by_source"] = {k: rows(v, cal) for k, v in s["by_source"].items()}
            s["calibrated"] = True
    return cals
