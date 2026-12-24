"""Gate, champion rule and month-end inputs of the run pipeline, on small hand-made results.

Run: python3 tests/test_pipeline.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import finish, plan  # noqa: E402

T = plan.T1
BASE, A, B = plan.BASELINE[T], f"{T}/05_lightgbm_quantile", f"{T}/11_timesfm"


def res(name, p50s, actual, mae, cov):
    keys = [f"2020-01-31|{i}" for i in range(len(actual))]
    fc = [{"step": 1, "date": "2026-10-31", "p10": 1.0, "p50": 2.0, "p90": 3.0}]
    return {"model": name, "task": T, "agent": plan.MODELS[name][0], "errors": {},
            "sites": {"THREE": {"forecast": fc, "score": {"mae": mae, "coverage": cov, "mae_steps": [mae]},
                                "bt": {"key": keys, "actual": actual, "p50": p50s, "p10": p50s, "p90": p50s}}}}


actual = [10.0, 20.0, 30.0, 40.0]
results = {BASE: res(BASE, [25.0] * 4, actual, 10.0, 0.8),
           A: res(A, [12.0, 18.0, 33.0, 37.0], actual, 2.5, 0.8),   # passes
           B: res(B, [8.0, 22.0, 27.0, 43.0], actual, 2.5, 0.75)}   # passes; errors opposite to A
scores = finish.scores_from(results)
ev = finish.gate(T, "THREE", scores)
assert ev[BASE]["pass"] is None and ev[A]["pass"] and ev[B]["pass"], ev

c = finish.combine(T, "THREE", results, ev, "monthly", None)
assert c["champion"] == "ensemble", c  # A and B cancel out, the blend beats both by far
assert abs(sum(c["weights"].values()) - 1) < 1e-9

assert finish.cover_band({"n": 360, "mae_steps": [1, 2, 3]}) == (0.727, 0.873)  # 120 origins
assert finish.cover_band({}) == (0.7, 0.9)
results[A]["sites"]["THREE"]["score"].update(n=120, coverage=0.95)  # too wide: marked, but the MAE alone decides
got = finish.gate(T, "THREE", finish.scores_from(results))[A]
assert got["pass"] and not got["cover_ok"], got
results[A]["sites"]["THREE"]["score"]["coverage"] = 0.8
results[B]["sites"]["THREE"]["score"]["mae"] = 11.0  # B is now worse than the Baseline
ev = finish.gate(T, "THREE", finish.scores_from(results))
c = finish.combine(T, "THREE", results, ev, "monthly", None)
assert c["champion"] == A and c["weights"] == {A: 1.0}, c

# a daily run keeps the monthly choice, limited to the models that ran today
prev = {T: {"THREE": {"champion": "ensemble", "weights": {A: 0.6, B: 0.4}}}}
only_a = {A: results[A]}
c = finish.combine(T, "THREE", only_a, {}, "daily", prev)
assert c["champion"] == "ensemble" or c["weights"] == {A: 1.0}
c = finish.combine(T, "THREE", {A: results[A], B: results[B]}, {}, "daily", prev)
assert c["reused"] and abs(c["weights"][A] - 0.6) < 1e-9

assert finish.nan_free({"x": float("nan"), "y": [1.0]}) == {"x": None, "y": [1.0]}

# Daily Nowcast: 20 days seen (1 a day) + 7 forecast days (2 a day) + 4 days at the day average (3 a day)
import pandas as pd  # noqa: E402
days = pd.date_range("2026-10-01", "2026-10-20")
hist = pd.DataFrame({"date": pd.date_range("2025-10-01", "2026-10-20")})
hist["y"] = [3.0 if d < days[0] else 1.0 for d in hist["date"]]
finish.data_prep.daily = lambda c: hist
fc = [{"step": i + 1, "date": f"2026-10-{21 + i}", "p10": 1.0, "p50": 2.0, "p90": 4.0} for i in range(7)]
nc = finish.daily_nowcast("PS", "2026-10-31", {"PS": fc}, True)
assert nc["seen"] == 20 and nc["daily_forecast"] == 14 and nc["day_average"] == 12 and nc["p50"] == 46, nc
assert nc["days_left"] == 11 and nc["p10"] < 46 < nc["p90"]
assert finish.daily_nowcast("PS", "2026-10-31", {}, True) is None  # no daily forecast: monthly stays
# Champion picked for the tail: its month P50 spread by the day-average shape (days 1-20 average 2, 21-31 3: month 73)
nc = finish.daily_nowcast("PS", "2026-10-31", {"PS": fc}, True, champion_month=73.0)
assert nc["day_average"] == 12 and nc["tail_method"] == "champion", nc
nc = finish.daily_nowcast("PS", "2026-10-31", {"PS": fc}, True, champion_month=146.0)
assert nc["day_average"] == 24 and nc["p50"] == 58, nc

# Tail choice: past years 1 a day, 2016 2 a day. A champion that knew 2016's level wins the tail; a wrong one loses (29 Feb has no past average)
hist2 = pd.DataFrame({"date": pd.date_range("2014-01-01", "2016-12-31")})
hist2["y"] = [2.0 if d.year == 2016 else 1.0 for d in hist2["date"]]
finish.data_prep.daily = lambda c: hist2
def bt1(p50):
    keys = [f"{m.strftime('%Y-%m-%d')}|1" for m in pd.date_range("2015-12-31", "2016-10-31", freq="ME")]
    return {"key": keys, "actual": [None] * len(keys), "p10": [None] * len(keys), "p90": [None] * len(keys),
            "p50": [p50(k) for k in keys]}
days_in = lambda k: (pd.Period(k[:7], "M") + 1).days_in_month
good = {"x": {"sites": {"PS": {"bt": bt1(lambda k: 2.0 * days_in(k))}}}}
tc = finish.tail_choice("PS", good, {"champion": "x"})
assert tc["method"] == "champion" and tc["mae_champion"] < 0.2 and tc["n"] == 33, tc
bad = {"x": {"sites": {"PS": {"bt": bt1(lambda k: 0.5 * days_in(k))}}}}
assert finish.tail_choice("PS", bad, {"champion": "x"})["method"] == "day_average"
assert finish.tail_choice("PS", {}, {"champion": "x"}) is None
finish.data_prep.daily = lambda c: hist
print("ok")

# Forecast-rain archive: hourly Previous Runs JSON -> daily rain per source and lead
import numpy as np  # noqa: E402
from pipeline import data_prep, runner  # noqa: E402
hours = pd.date_range("2024-06-01", periods=48, freq="h")
js = {"time": [h.strftime("%Y-%m-%dT%H:%M") for h in hours],
      "precipitation_previous_day1_ecmwf_ifs025": [1.0] * 48,
      "precipitation_previous_day2_ecmwf_ifs025": [0.5] * 30 + [None] * 18}
arc = data_prep.parse_archive(js, 2)
assert list(arc) == ["ECMWF"] and arc["ECMWF"].loc["2024-06-01", 1] == 24 and arc["ECMWF"].loc["2024-06-01", 2] == 12
assert np.isnan(arc["ECMWF"].loc["2024-06-02", 2])  # only 6 hours: left empty


class Echo:  # inflow = forecast rain, so a source's error is its rain error
    def fit(self, df):
        return self

    def predict(self, df, h, fut):
        return pd.DataFrame({"p50": fut["rain"].to_numpy(float)})


days = pd.date_range("2024-06-01", periods=200)
truth = pd.Series(np.arange(200) % 7, index=days, dtype=float)
df = pd.DataFrame({"date": days, "y": truth.to_numpy(), "rain": truth.to_numpy()})
good = pd.DataFrame({s: truth for s in range(1, 8)})
arch = {"ECMWF": good, "GFS": good + 2}
sc = runner.source_backtest(type("M", (), {"Model": Echo}), {}, df, arch, 7)
assert sc["ECMWF"]["mae"] == 0 and sc["GFS"]["mae"] == 2 and sc["blend"]["mae"] == 1 and sc["observed_rain"]["mae"] == 0, sc
print("ok archive")

# A run cancelled on the website before GitHub picked it up stops at start and is not reopened as running
import argparse  # noqa: E402
from pipeline import __main__ as cli, store  # noqa: E402
_saved = (store.enabled, store.select, store.create_run)
store.enabled = lambda: True
store.select = lambda table, query: [{"stage": "cancelled"}]
store.create_run = lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not reopen a cancelled run"))
try:
    cli.cmd_start(argparse.Namespace(run_id="r1", kind="daily", models=None, trigger="manual"))
    raise AssertionError("start should stop")
except SystemExit as e:
    assert "cancelled" in str(e)
finally:
    store.enabled, store.select, store.create_run = _saved
print("cancel guard ok")

# The backup schedule runs only when no run of that kind started recently; a failed check still runs
import io, contextlib  # noqa: E402,E401
_saved = (store.enabled, store.select)
store.enabled = lambda: True
try:
    for rows, want in (([{"id": "x"}], "due=false"), ([], "due=true")):
        seen = []
        store.select = lambda table, query, rows=rows: seen.append(query) or rows
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.cmd_due(argparse.Namespace(kind="daily"))
        assert want in out.getvalue(), out.getvalue()
        assert "kind=eq.daily" in seen[0] and "status=in.(running,done)" in seen[0]
    store.select = lambda table, query: (_ for _ in ()).throw(RuntimeError("down"))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cli.cmd_due(argparse.Namespace(kind="monthly"))
    assert "due=true" in out.getvalue()
finally:
    store.enabled, store.select = _saved
print("due ok")


# Daily runs show the whole year: months 5-12 come from the newest monthly run
row = lambda i, d: {"step": i, "date": d, "p10": 1.0, "p50": 2.0, "p90": 3.0}
months = ["2026-11-30", "2026-12-31", "2027-01-31", "2027-02-28", "2027-03-31", "2027-04-30",
          "2027-05-31", "2027-06-30", "2027-07-31", "2027-08-31", "2027-09-30", "2027-10-31"]
out = {"tasks": {plan.T1: {"THREE": {"final": [row(i + 1, d) for i, d in enumerate(months[:4])],
                                     "models": {"a": {"forecast": [row(i + 1, d) for i, d in enumerate(months[:4])]},
                                                "b": {"forecast": [row(1, months[0])]}}},
                           "PS": {"final": None}}}}
prev = {"tasks": {plan.T1: {"THREE": {"final": [row(i + 1, d) for i, d in enumerate(months)],
                                      "models": {"a": {"forecast": [row(i + 1, d) for i, d in enumerate(months)]}}}}}}
finish.extend_year(out, prev)
fin = out["tasks"][plan.T1]["THREE"]["final"]
assert [r["date"] for r in fin] == months and [r["step"] for r in fin] == list(range(1, 13))
assert "source" not in fin[3] and fin[4]["source"] == "monthly_run"
assert out["tasks"][plan.T1]["PS"]["final"] is None
models = out["tasks"][plan.T1]["THREE"]["models"]
assert len(models["a"]["forecast"]) == 12 and len(models["b"]["forecast"]) == 1  # b not in the monthly run
finish.extend_year(out, {})  # no monthly run yet: unchanged
assert len(fin) == 12
print("extend year ok")


# Heavy forecast rain: the 1-7 day final switches to the dam's hydrology model
hydro_rows = [{"step": k, "date": f"2026-09-{23 + k}", "p10": 5.0, "p50": 9.0, "p90": 15.0} for k in range(1, 8)]
ml_rows = [{**r, "p50": 1.0} for r in hydro_rows]
res = {plan.HEAVY_RAIN_MODEL["NPL"]: {"task": plan.T1B, "sites": {"NPL": {"forecast": hydro_rows, "rain7": 160.0}}},
       f"{plan.T1B}/05_lightgbm_storm": {"task": plan.T1B, "sites": {"NPL": {"forecast": ml_rows, "rain7": 160.0}}}}
fin, info = finish.heavy_rain_switch("NPL", res, ml_rows)
assert fin[0]["p50"] == 9.0 and info["model"] == plan.HEAVY_RAIN_MODEL["NPL"] and info["rain7_mm"] == 160.0
for r in res.values():
    r["sites"]["NPL"]["rain7"] = 40.0
fin, info = finish.heavy_rain_switch("NPL", res, ml_rows)
assert fin is ml_rows and info is None
print("heavy rain switch ok")


# Storm Trigger: months 1-2 raised to the ESP with the storm rain, never lowered, later months untouched
def frow(k, d, p50):
    return {"step": k, "date": d, "p10": p50 * 0.5, "p50": p50, "p90": p50 * 2}


ds = ["2026-09-30", "2026-10-31", "2026-11-30"]
out = {"tasks": {plan.T1: {"THREE": {"final": [frow(1, ds[0], 46.0), frow(2, ds[1], 80.0), frow(3, ds[2], 30.0)]},
                           "PS": {"final": [frow(1, ds[0], 52.0)]}}}}
res = {plan.STORM_MODEL: {"task": plan.T1, "sites": {
    "THREE": {"storm_rain7": 204.0, "storm": [frow(1, ds[0], 94.0), frow(2, ds[1], 60.0)]},
    "PS": {"storm_rain7": 40.0}}}}
finish.apply_storm(out, res)
fin = out["tasks"][plan.T1]["THREE"]["final"]
assert fin[0]["p50"] == 94.0 and fin[0]["source"] == "storm_trigger" and fin[0]["p90"] == 188.0
assert fin[1]["p50"] == 80.0 and "source" not in fin[1] and fin[2]["p50"] == 30.0
info = out["tasks"][plan.T1]["THREE"]["storm_trigger"]
assert info["rain7_mm"] == 204.0 and [c["step"] for c in info["changed"]] == [1]
ps = out["tasks"][plan.T1]["PS"]
assert ps["final"][0]["p50"] == 52.0 and ps["storm_rain7_mm"] == 40.0 and "storm_trigger" not in ps
print("storm trigger ok")

# Station QC: a dead gauge (0 mm) is left out once the others have had real rain
days = pd.date_range("2026-08-01", periods=60)
tab = pd.DataFrame({"good": 10.0, "dead": 0.0}, index=days)
m = data_prep.qc_mean(tab)
assert m.iloc[:19].eq(5.0).all() and m.iloc[-1] == 10.0
print("station qc ok")

# DirectQuantile heavy weights: storm variant fits and predicts
from common.tabular import DirectQuantile  # noqa: E402
from functools import partial  # noqa: E402
from common.features import build  # noqa: E402
rng = np.random.default_rng(0)
d = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=400)})
d["rain"] = rng.gamma(0.5, 10, len(d))
d["y"] = d["rain"].rolling(3, min_periods=1).mean() / 5
dq = DirectQuantile(horizon=3, builder=partial(build, lags=(1, 2), sums={"rain": (1, 3)}), future_features=("rain",),
                    future_mode="both", heavy=5.0, params={"n_estimators": 20}).fit(d)
fc = dq.predict(d, 3, pd.DataFrame({"rain": [50.0, 0.0, 0.0]}))
assert len(fc) == 3 and fc["p50"].notna().all()
print("weighted quantile ok")

# A reused daily forecast keeps the forecast rain it was made with
res = {}
finish.reuse(res, {f"{plan.T1B}/04_hbv": ["NPL"]},
             {"tasks": {plan.T1B: {"NPL": {"rain7_mm": 120.0, "models": {f"{plan.T1B}/04_hbv": {"agent": "hydro",
                                                                                      "forecast": hydro_rows}}}}}}, "daily")
assert finish.rain7("NPL", res) == 120.0
print("reuse rain7 ok")

# Far months: where the champion does not beat the Baseline in the 12-month backtest, the final uses the Baseline
def bt12(errs):
    keys = [f"20{16 + o}-01-31|{s}" for o in range(3) for s in range(1, 13)]
    return {"key": keys, "actual": [100.0] * len(keys), "p10": [0.0] * len(keys), "p90": [200.0] * len(keys),
            "p50": [100.0 + errs[int(k.split("|")[1]) - 1] for k in keys]}
fc12 = lambda v: [{"step": s, "date": months[s - 1], "p10": v - 1, "p50": v, "p90": v + 1} for s in range(1, 13)]
champ = f"{T}/11_timesfm_inflow"
res = {champ: {"task": T, "sites": {"PS": {"forecast": fc12(50.0), "bt12": bt12([5, 6, 7, 10, 9, 12, 12, 12, 12, 12, 12, 12])}}},
       BASE: {"task": T, "sites": {"PS": {"forecast": fc12(30.0), "bt12": bt12([10] * 12)}}}}
far = finish.far_months("PS", res, {"champion": champ})
assert far["baseline"] == BASE and far["steps"] == [4, 6, 7, 8, 9, 10, 11, 12], far   # step 5 (9 < 10*0.98) keeps the model
fin = finish.apply_far(fc12(50.0), res, "PS", far)
assert [r["p50"] for r in fin] == [50, 50, 50, 30, 50] + [30] * 7 and fin[3]["source"] == "baseline_far"
assert finish.far_months("PS", res, {"champion": BASE}) is None
assert finish.apply_far(fc12(50.0), res, "PS", None)[5]["p50"] == 50.0
# +sum models get a 12-month backtest too
parts = {p: {"forecast": fc12(10.0), "bt": bt12([1] * 12), "bt12": bt12([1] * 12)} for p in plan.PARTS["THREE"]}
res = {champ: {"task": T, "agent": "foundation", "kind": "monthly", "sites": parts, "errors": {}}}
finish.add_sums(res)
assert len(res[champ + plan.SUM]["sites"]["THREE"]["bt12"]["key"]) == 36
print("far months ok")

# Backtest cache (2026-12-02): unchanged origins are reused, a changed past row recomputes from that row on,
# and the actual is always read from the current data.
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import backtest  # noqa: E402


class Mean:
    fits = 0

    def fit(self, df):
        Mean.fits += 1
        self.m = float(df["y"].mean())
        return self

    def predict(self, df, horizon=1, future=None):
        v = np.full(horizon, self.m)
        return pd.DataFrame({"p10": v - 1, "p50": v, "p90": v + 1})


df = pd.DataFrame({"date": pd.date_range("2010-01-31", periods=60, freq="ME"), "y": np.arange(60.0)})
org = list(range(36, 60))
b1 = backtest.run(Mean, df, org, 3, code="x")
Mean.fits = 0
b2 = backtest.run(Mean, df, org, 3, code="x", cache=b1.attrs["cache"])
assert Mean.fits == 0 and b2.attrs["reused"] == len(org) and b2["p50"].equals(b1["p50"])
df2 = df.copy()
df2.loc[50, "y"] = 999.0  # a revised value at row 50: origins after it are recomputed
b3 = backtest.run(Mean, df2, org, 3, code="x", cache=b1.attrs["cache"])
assert b3.attrs["reused"] == 50 - 36 + 1 and Mean.fits == 60 - 51
assert backtest.run(Mean, df, org, 3, code="y", cache=b1.attrs["cache"]).attrs["reused"] == 0  # code changed
print("backtest cache ok")


# A run stops when the newest observed inflow is too old to forecast from (refresh failed, stale fallback data)
import os, tempfile, datetime as _dt  # noqa: E402,E401
with tempfile.TemporaryDirectory() as tmp:
    _env = os.environ.get("FORECAST_DATA_DIR")
    os.environ["FORECAST_DATA_DIR"] = tmp
    try:
        def _write(last):
            for site in data_prep.DAMS:
                days = pd.date_range(last - _dt.timedelta(days=3), last + _dt.timedelta(days=2))
                inflow = [1.0] * 4 + [None, None]  # the last two rows have rain but no inflow yet
                pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "inflow_mcm_rid": inflow}).to_csv(
                    Path(tmp) / f"daily_{site}.csv", index=False)
        today = _dt.date(2026, 12, 7)
        _write(_dt.date(2026, 12, 5))
        ends, age = cli.data_end(today)
        assert age == 2 and set(ends.values()) == {_dt.date(2026, 12, 5)}, (ends, age)
        _write(_dt.date(2026, 10, 24))
        assert cli.data_end(today)[1] == 44
        _orig = cli.data_end
        cli.data_end = lambda: _orig(today)
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                cli.cmd_fresh(argparse.Namespace())
            raise AssertionError("stale data must stop the run")
        except SystemExit:
            assert "fresh=false" in out.getvalue() and "ใช้ผลรอบก่อน" in out.getvalue(), out.getvalue()
        finally:
            cli.data_end = _orig
    finally:
        if _env is None:
            os.environ.pop("FORECAST_DATA_DIR")
        else:
            os.environ["FORECAST_DATA_DIR"] = _env
print("fresh ok")

# Task 1B P10-P90 calibration: actual = P50 + N(0, 1) with a range of +-0.3 (far too narrow) is widened to hold ~80%,
# the P50 stays, only the past is used, and a forecast that was already calibrated is not corrected twice
import copy  # noqa: E402
import numpy as np  # noqa: E402
from pipeline import calibrate  # noqa: E402
rng = np.random.default_rng(0)
orig = pd.date_range("2016-01-01", periods=800, freq="5D")
keys = [f"{d.date()}|{s}" for d in orig for s in range(1, 8)]
act = (10 + rng.normal(0, 1, len(keys))).tolist()
narrow = {"key": keys, "actual": act, "p10": [9.7] * len(keys), "p50": [10.0] * len(keys), "p90": [10.3] * len(keys)}
new_bt, cal, sc = calibrate.backtest(narrow)
assert abs(sc["coverage"] - 0.8) < 0.03 and new_bt["p50"] == narrow["p50"], sc
assert 0.8 < cal["hi"]["1"] < 1.2 and 0.8 < cal["lo"]["7"] < 1.2, cal
later = {**narrow, "actual": act[:-7 * 200] + [50.0] * (7 * 200)}  # changing the future must not change the past
assert calibrate.backtest(later)[0]["p90"][:7 * 500] == new_bt["p90"][:7 * 500]
assert calibrate.backtest({k: v[:7 * 50] for k, v in narrow.items()}) is None  # under a year of origins
L1B = f"{plan.T1B}/06_lstm_seq2seq"
fc7 = [{"step": i, "date": f"2026-12-{i:02d}", "p10": 0.1, "p50": 0.2, "p90": 0.3} for i in range(1, 8)]
one = {L1B: {"model": L1B, "task": plan.T1B, "sites": {"DK": {"forecast": copy.deepcopy(fc7), "bt": narrow,
                                                              "score": {"mae": 0.8, "coverage": 0.24, "n": 5600,
                                                                        "mae_steps": [0.8] * 7}}}}}
cals = calibrate.apply(one)
got = one[L1B]["sites"]["DK"]
assert got["forecast"][0]["p10"] == 0.0 and got["forecast"][0]["p90"] > 1.0 and got["forecast"][0]["p50"] == 0.2
assert got["score"]["coverage_raw"] == 0.24 and got["score"]["mae"] == 0.8
day = {L1B: {"task": plan.T1B, "sites": {"DK": {"forecast": copy.deepcopy(fc7)}, "KY": {"forecast": copy.deepcopy(fc7)}}}}
assert calibrate.apply(day, cals)[L1B] == {"DK": cals[L1B]["DK"]}  # daily: the monthly correction
assert day[L1B]["sites"]["DK"]["forecast"] == got["forecast"] and day[L1B]["sites"]["KY"]["forecast"] == fc7
calibrate.apply(day, cals)  # as a reused forecast: unchanged
assert day[L1B]["sites"]["DK"]["forecast"] == got["forecast"]
assert np.allclose(calibrate._shift(0.0, 0.01, 0.05, -0.5, -0.5), (0.005, 0.03))  # a dry-season range is halved at most, never gone
assert calibrate._shift(1.0, 5.0, 9.0, -0.5, 0.5) == (1.5, 9.5)
print("1B calibration ok")

# Task 1 calibration: only where it makes the range better; '+sum' adds the uncorrected parts, then gets its own
mkeys = [f"{d.date()}|{s}" for d in pd.date_range("2016-01-31", periods=130, freq="ME") for s in range(1, 13)]
mact = (10 + rng.normal(0, 1, len(mkeys))).tolist()
mbt = lambda half: {"key": mkeys, "actual": mact, "p10": [10 - half] * len(mkeys), "p50": [10.0] * len(mkeys),
                    "p90": [10 + half] * len(mkeys)}
new_bt, cal, sc = calibrate.backtest(mbt(0.3), T)
assert abs(sc["coverage"] - 0.8) < 0.08 and sc["cover_origins"] == 130 - 48, sc
assert new_bt["p10"][:48 * 12] == mbt(0.3)["p10"][:48 * 12]  # first 4 years stay as they were
cut = 100 * 12  # origins from no. 100 on: their outcomes must not reach the origins before
later = {**mbt(0.3), "actual": mact[:cut] + [50.0] * (len(mact) - cut)}
assert calibrate.backtest(later, T)[0]["p90"][:88 * 12] == new_bt["p90"][:88 * 12]
assert calibrate.backtest(mbt(1.2816), T) is None  # already an 80% range: left alone
short = lambda b: {q: [x for k, x in zip(b["key"], v) if int(k.split("|")[1]) <= 3] for q, v in b.items()}
fc12 = [{"step": i, "date": f"2027-{i:02d}-28", "p10": 9.7, "p50": 10.0, "p90": 10.3} for i in range(1, 13)]
site_ = lambda: {"forecast": copy.deepcopy(fc12), "bt12": mbt(0.3), "bt": short(mbt(0.3)),
                 "score": {"mae": 0.8, "coverage": 0.24, "n": 390, "mae_steps": [0.8] * 3}}
month = {A: {"model": A, "task": T, "agent": "ml", "kind": "monthly", "errors": {},
             "sites": {p: site_() for p in ("DK", "KY", "NPL")}}}
finish.add_sums(month)
plain = copy.deepcopy(month[A + plan.SUM]["sites"]["THREE"]["forecast"])
cals = calibrate.apply(month)
dk, total = month[A]["sites"]["DK"], month[A + plan.SUM]["sites"]["THREE"]
assert dk["calibrated"] and dk["forecast"][0]["p90"] > 10.8 and dk["raw"] == fc12 and dk["forecast"][0]["p50"] == 10.0
assert len(dk["bt"]["key"]) == 390 and dk["bt"]["p90"][-1] == [x for k, x in zip(mkeys, dk["bt12"]["p90"]) if k.endswith("|3")][-1]
# a daily run that reuses the parts rebuilds the same sum
daily_ = {A: {"model": A, "task": T, "agent": "ml", "kind": "daily", "errors": {}, "sites": {
    p: {k: copy.deepcopy(v) for k, v in month[A]["sites"][p].items() if k in ("forecast", "raw", "calibrated")}
    for p in ("DK", "KY", "NPL")}}}
finish.add_sums(daily_)
assert daily_[A + plan.SUM]["sites"]["THREE"]["forecast"] == plain
calibrate.apply(daily_, cals)
assert daily_[A + plan.SUM]["sites"]["THREE"]["forecast"] == total["forecast"]
assert daily_[A]["sites"]["DK"]["forecast"] == dk["forecast"]
print("monthly calibration ok")

# PS has no dam rain: its rain models get the catchment rain before the station rain starts, live and in the backtest
import common.data as _cd  # noqa: E402
import common.daily_rain as _dr  # noqa: E402
from pipeline import runner as _rn  # noqa: E402
_keep = _cd.daily_frame, _dr.daily_rain, _rn.data_prep.daily
_days = pd.date_range("2024-01-01", periods=60)
_bare = pd.DataFrame({"date": _days, "y": 1.0, "rain": np.nan})
_live = _bare.assign(rain=[np.nan] * 40 + [5.0] * 20)
try:
    _cd.daily_frame = lambda s: _bare.copy()
    _rn.data_prep.daily = lambda s: _live.copy()
    _dr.daily_rain = lambda s: pd.Series(2.0, index=_days)
    for got in (_rn.live_daily("PS", True), _rn.daily_frame_for_backtest("PS", True)[0]):
        assert got["rain"].tolist() == [2.0] * 40 + [5.0] * 20
    assert _rn.live_daily("PS", False)["rain"].isna().sum() == 40  # models without rain: unchanged
    def _down(s): raise OSError
    _dr.daily_rain = _down
    assert _rn.live_daily("PS", True)["rain"].isna().sum() == 40 and _rn.daily_frame_for_backtest("PS", True)[0] is None
finally:
    _cd.daily_frame, _dr.daily_rain, _rn.data_prep.daily = _keep
print("PS rain fill ok")
