"""Run one model for every site: forecast from today and, on monthly runs, the rolling backtest."""
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from common import backtest
from common.metrics import coverage, mae
from common.registry import load

from . import data_prep, fingerprint, plan

warnings.filterwarnings("ignore")

# Backtest windows. Both grow every month (2026-11-09): origins from 2016 to the latest month/day with recorded
# inflow, so recent years (and storms) count in the model choice. All history before each origin is still used:
# training on only the last 15/10/5 years was the same or worse (experiments/train_window, 5 y about +12% MAE).
M_FIRST, M_LAST, M_STEPS_SCORED = "2016-01-01", None, 3
D_FIRST, D_EVERY, D_RAIN_END = "2016-01-01", 5, "2020-09-10"
# Source test: archived forecast rain exists from about 2024; station rain fills the daily rain from May 2024
S_FIRST, S_MIN_DAYS = "2024-06-01", 60

# Backtest results kept in the repo (user, 2026-12-02): backtests/<task>/<model>/<site>.csv, one row per origin and
# step with P10/P50/P90, the actual known at the run, and the origin's input hash. A monthly run reuses every
# cell whose inputs and code did not change and computes only new origins (the new month), so the model can be
# refitted at every origin, as the live forecast is, without recomputing ten years each month. The finish step
# commits the new files to main; delete a file (or the folder) to make the next monthly run compute it again.
ROOT = Path(__file__).resolve().parent.parent
BT_DIR = ROOT / "backtests"
BT_OUT = Path(os.environ.get("BT_CACHE_OUT") or BT_DIR)
# stop refitting after this long in one job (the job limit is 300 min): later cells reuse the last fit, uncached
JOB_T0, JOB_BUDGET_S = time.time(), float(os.environ.get("BT_BUDGET_MIN", "230")) * 60


def _rows(fc, dates):
    return [{"step": int(s), "date": d, "p10": data_prep.clean(a), "p50": data_prep.clean(b), "p90": data_prep.clean(c)}
            for s, d, a, b, c in zip(fc["step"], dates, fc["p10"], fc["p50"], fc["p90"])]


def _score(bt, steps=None):
    b = bt.dropna(subset=["actual"])
    if steps:
        b = b[b["step"] <= steps]
    if not len(b):
        return None
    per = [mae(g["actual"], g["p50"]) for _, g in b.groupby("step")]
    return {"mae": mae(b["actual"], b["p50"]), "coverage": coverage(b["actual"], b["p10"], b["p90"]),
            "n": int(len(b)), "mae_steps": [round(v, 4) for v in per]}


def _bt_json(bt, steps=None):
    b = bt if not steps else bt[bt["step"] <= steps]
    return {"key": [f"{str(o)[:10]}|{s}" for o, s in zip(b["origin"], b["step"])],
            "actual": [data_prep.clean(v) for v in b["actual"]],
            "p10": [data_prep.clean(v) for v in b["p10"]], "p50": [data_prep.clean(v) for v in b["p50"]],
            "p90": [data_prep.clean(v) for v in b["p90"]]}


def _cache_path(root, name, site):
    task, model = plan.base(name).split("/")
    return root / task / model / f"{site}.csv"


def load_cache(name, site):
    p = _cache_path(BT_DIR, name, site)
    if not p.exists():
        return {}
    b = pd.read_csv(p).sort_values(["h", "step"])
    return {h: tuple(g[q].to_numpy(float) for q in ("p10", "p50", "p90")) for h, g in b.groupby("h", sort=False)}


def save_cache(name, site, bt):
    """The cells of this run (cached or new, not the uncached late ones), with the actual known now."""
    cols = ["origin", "step", "p10", "p50", "p90", "actual", "h"]
    p = _cache_path(BT_OUT, name, site)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not len(bt):  # a backfill share with no refit block of its own
        pd.DataFrame(columns=cols).to_csv(p, index=False)
        return
    keep = bt[bt["h"].isin(set(bt.attrs.get("cache", {})))]
    out = keep.assign(origin=keep["origin"].astype(str).str[:10])[cols]
    out.round(4).to_csv(p, index=False)


def cached_backtest(name, site, make, df, origins, horizon, future_cols=(), refit_every=1, chunk=None):
    code = fingerprint.backtest_code(name)
    bt = backtest.run(make, df, origins, horizon, future_cols=future_cols, refit_every=refit_every,
                      cache=load_cache(name, site), code=code, deadline=None if chunk else JOB_T0 + JOB_BUDGET_S,
                      chunk=chunk)
    save_cache(name, site, bt)
    if chunk:
        origins = sorted(set(bt["origin"])) if len(bt) else []
    info = {"origins": len(origins), "reused": bt.attrs["reused"], "computed": len(origins) - bt.attrs["reused"],
            "late": bt.attrs["late"], "refit_every": refit_every}
    print(f"{name} {site} backtest {info}", flush=True)
    return bt, info


def monthly_site(name, site, kind):
    mod, kw, h = load(plan.folder(name)), plan.kwargs(name), plan.HORIZON[(kind, plan.T1)]
    df = data_prep.monthly(site)
    m = mod.Model(**kw).fit(df)
    fc = m.predict(df, h)
    out = {"forecast": _rows(fc, data_prep.month_ends(df["date"].iloc[-1], h))}
    if name == plan.STORM_MODEL:
        try:
            out.update(storm_forecast(m, df, h))
        except Exception as e:  # noqa: BLE001 - the trigger is optional, the normal forecast stays
            out["storm_error"] = f"{type(e).__name__}: {e}"[:200]
    if kind == "monthly":
        bt, out["bt_info"] = cached_backtest(name, site, *monthly_bt_args(name, mod, kw, df))
        out["score"] = _score(bt, M_STEPS_SCORED)
        out["bt"] = _bt_json(bt, M_STEPS_SCORED)
        out["bt12"] = _bt_json(bt)  # all 12 steps, for the fixed-in-January vs rolling sheet
    return out


def monthly_bt_args(name, mod, kw, df):
    """make, rows, origins, horizon, future columns, refit interval of a Task 1 backtest"""
    n_obs = df["y"].last_valid_index() + 1
    d = df["date"].astype(str).str[:10]
    origins = [i for i in df.index[:n_obs] if M_FIRST <= d[i] and (M_LAST is None or d[i] <= M_LAST)
               and pd.notna(df["y"][i])]
    return lambda: mod.Model(**kw), df.iloc[:n_obs], origins, 12, (), plan.REFIT_EVERY.get(name, 1)


def daily_bt_args(name, mod, kw, site, h):
    """The same for Task 1B (None when the site has no data for this model)"""
    rain = name in plan.RAIN_MODELS
    hist, last = daily_frame_for_backtest(site, rain)
    if hist is None:
        return None
    d = hist["date"].astype(str).str[:10]
    origins = [i for i in hist.index[(d >= D_FIRST) & (d <= last)][::D_EVERY] if pd.notna(hist["y"][i])]
    return lambda: mod.Model(**kw), hist, origins, h, ("rain",) if rain else (), plan.REFIT_EVERY_DAILY


def backfill(name, site, chunk):
    """One share of a first full backtest (pipeline backfill): only the cells, no forecast."""
    mod, kw = load(plan.folder(name)), plan.kwargs(name)
    if name.startswith(plan.T1):
        args = monthly_bt_args(name, mod, kw, data_prep.monthly(site))
    else:
        args = daily_bt_args(name, mod, kw, site, plan.HORIZON[("monthly", plan.T1B)])
    if args is None:
        return None
    return cached_backtest(name, site, *args, chunk=chunk)[1]


def storm_forecast(m, df, h):
    """Storm Trigger: 7-day forecast rain per dam of the site (mean of the sources) from the day after its last
    daily inflow. When the site mean reaches plan.STORM_RAIN_MM, the ESP forecast with that rain."""
    rain, totals = {}, []
    for part, p in m.parts.items():
        first = p.d.index[-1] + pd.Timedelta(days=1)
        r, _ = data_prep.switch_rain(part, first, plan.STORM_DAYS)  # WN3 > WN2 > ECMWF > mean of sources
        if r is None:
            return {}
        mean = r["rain"].to_numpy(float)
        rain[part] = pd.Series(mean, index=pd.date_range(first, periods=plan.STORM_DAYS, freq="D"))
        totals.append(float(mean.sum()))
    r7 = round(float(np.mean(totals)), 1)
    out = {"storm_rain7": r7}
    if r7 >= plan.STORM_RAIN_MM:
        fc = m.predict(df, h, future=rain)
        out["storm"] = _rows(fc, data_prep.month_ends(df["date"].iloc[-1], h))[:plan.STORM_STEPS]
    return out


def source_backtest(mod, kw, df, archive, h):
    """MAE of the 7-day inflow forecast when fed each source's past forecast rain (step s = rain forecast s days
    ahead), on origins every 5 days from S_FIRST. Also the equal-weight blend of sources, and observed rain."""
    d = df["date"]
    last = len(df) - h
    origins = [i for i in df.index[(d >= S_FIRST)][::D_EVERY] if i <= last and df["y"].iloc[i:i + h].notna().all()]
    errs, model = {}, None
    for k, i in enumerate(origins):
        if model is None or k % 73 == 0:
            model = mod.Model(**kw).fit(df.iloc[:i])
        hist = df.iloc[:i + 1].copy()
        hist.loc[hist.index[-1], "y"] = np.nan
        act = df["y"].iloc[i:i + h].to_numpy(float)
        days = d.iloc[i:i + h]
        p50 = {}
        for src, a in archive.items():
            rain = [a[s].get(day, np.nan) if s in a else np.nan for s, day in zip(range(1, h + 1), days)]
            if np.isnan(rain).any():
                continue
            p50[src] = model.predict(hist, h, pd.DataFrame({"rain": rain}))["p50"].to_numpy(float)
        if not p50:
            continue
        for src, v in p50.items():
            errs.setdefault(src, []).extend(np.abs(v - act))
        errs.setdefault("blend", []).extend(np.abs(np.mean(list(p50.values()), axis=0) - act))
        obs = df["rain"].iloc[i:i + h].fillna(0).reset_index(drop=True).to_frame()
        errs.setdefault("observed_rain", []).extend(np.abs(model.predict(hist, h, obs)["p50"].to_numpy(float) - act))
    return {s: {"mae": round(float(np.mean(e)), 4), "n": len(e)} for s, e in errs.items() if len(e) >= S_MIN_DAYS}


def daily_site(name, site, kind, source_mae=None):
    mod, kw, h = load(plan.folder(name)), plan.kwargs(name), plan.HORIZON[(kind, plan.T1B)]
    rain = name in plan.RAIN_MODELS
    df = live_daily(site, rain)
    first = df["date"].iloc[-1] + pd.Timedelta(days=1)
    futures = data_prep.forecast_rain(site, first, h) if rain else {}
    cur = data_prep.with_forecast_row(df)
    m = mod.Model(**kw).fit(df)
    dates = [d.strftime("%Y-%m-%d") for d in pd.date_range(first, periods=h, freq="D")]
    out, scores = {}, None
    if rain and kind == "monthly":  # weight the sources by their past forecast-rain errors
        archive = data_prep.rain_archive(site, S_FIRST, df["date"].iloc[-1].date())
        scores = source_backtest(mod, kw, df, archive, h) if archive else None
        if scores:
            source_mae = {k: v["mae"] for k, v in scores.items()}
    if futures:
        out["rain7"] = round(float(np.mean([f["rain"].to_numpy(float)[:h].sum() for f in futures.values()])), 1)
    sw, sw_src = data_prep.switch_rain(site, first, h, futures) if rain else (None, None)
    if sw is not None:  # heavy-rain switch: 7-day rain WN3 > WN2 > ECMWF, and the hydrology forecast with that rain
        out["rain7"], out["rain7_source"] = round(float(sw["rain"].sum()), 1), sw_src
        if plan.HEAVY_RAIN_MODEL.get(site) == name:
            out["forecast_switch"] = _rows(m.predict(cur, h, sw), dates)
    if rain and futures:
        ens = load(f"{plan.T1B}/90_rain_source_ensemble").Model(base=m)
        if source_mae and all(s in source_mae for s in futures):
            ens.set_source_mae({s: source_mae[s] for s in futures})
        fc = ens.predict(cur, h, futures)  # base model is already fitted
        out["by_source"] = {s: _rows(f, dates) for s, f in ens.members.items()}
    else:
        fc = m.predict(cur, h)
        if rain:
            out["note"] = "ไม่มีฝนพยากรณ์ ใช้ฝน 0 มม."
    if sw_src in data_prep.MODEL_RAIN_SOURCES:  # every rain model: WN3 > WN2 > ECMWF (user, 15 Nov 2026)
        fc = m.predict(cur, h, sw)
        out.setdefault("by_source", {})[sw_src] = _rows(fc, dates)
        out["rain_source"] = sw_src
        out.pop("note", None)
    out["forecast"] = _rows(fc, dates)
    if kind == "monthly":
        args = daily_bt_args(name, mod, kw, site, h)
        if args is not None:
            bt, out["bt_info"] = cached_backtest(name, site, *args)
            out["score"] = _score(bt)
            out["bt"] = _bt_json(bt)
    if scores:
        out["source_scores"] = scores
    return out


def live_daily(site, rain):
    """The daily rows a live model learns from: as in the backtest, a rain model at a reservoir without dam rain (PS)
    gets the catchment rain before its station rain starts (May 2024); it read those years as 0 mm before."""
    from common.data import daily_frame
    df = data_prep.daily(site)
    if rain and daily_frame(site)["rain"].notna().sum() <= 1500:
        try:
            from common.daily_rain import daily_rain
            df["rain"] = df["rain"].fillna(df["date"].map(daily_rain(site)))
        except Exception as e:  # noqa: BLE001 - without ERA5 the model learns from the station years only
            print(f"daily rain of {site} not filled ({type(e).__name__})", flush=True)
    return df


def daily_frame_for_backtest(site, rain):
    """Daily rows to the last recorded inflow, the forecast rain being the observed rain. Rain: the dam gauges to
    Sep 2020, then the station rain the live runs use (data_prep.daily, from 2024), and the days between filled
    with the catchment rain of common.daily_rain (district month totals spread with the ERA5 daily pattern).
    A reservoir without dam rain (PS): the catchment rain fills every year before the station rain (May 2024); models
    that need no rain are tested on its RID record."""
    from common.data import daily_frame
    gauged = daily_frame(site)["rain"].notna().sum() > 1500
    df = data_prep.daily(site) if gauged or rain else daily_frame(site)
    df = df.iloc[:df["y"].last_valid_index() + 1].reset_index(drop=True)
    if gauged or rain:
        gap = df["rain"].isna() & (df["date"] > D_RAIN_END if gauged else True)
        try:
            from common.daily_rain import daily_rain
            df.loc[gap, "rain"] = df.loc[gap, "date"].map(daily_rain(site)).to_numpy()
        except Exception as e:  # noqa: BLE001 - without ERA5 keep the gauge years only, as before
            print(f"daily backtest {site}: rain fill failed ({type(e).__name__}), test to Sep 2020", flush=True)
            if not gauged:
                return None, None
            df = df[df["date"] <= D_RAIN_END].reset_index(drop=True)
    return df, str(df["date"].iloc[-8])[:10]


def run(name, kind, sites=None, source_mae=None):
    """source_mae: {site: {source: MAE}} from the last monthly run, to weight the rain sources on daily runs."""
    task = name.split("/")[0]
    out = {"model": name, "task": task, "agent": plan.MODELS[name][0], "kind": kind, "sites": {}, "errors": {}}
    t0 = time.time()
    for site in sites or plan.sites(name):
        t = time.time()
        try:
            if task == plan.T1:
                res = monthly_site(name, site, kind)
            else:
                res = daily_site(name, site, kind, (source_mae or {}).get(site))
            res["seconds"] = round(time.time() - t, 1)
            out["sites"][site] = res
            print(f"{name} {site} ok {res['seconds']}s", flush=True)
        except Exception as e:  # noqa: BLE001 - one site failing must not stop the others
            out["errors"][site] = f"{type(e).__name__}: {e}"[:300]
            print(f"{name} {site} failed: {type(e).__name__}", flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    return out
