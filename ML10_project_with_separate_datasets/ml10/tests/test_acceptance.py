import sys, joblib, pandas as pd
sys.path.insert(0, "src")
from core import *

def test_AT01_maintenance_reset_boundary():
    df = load_features()
    m = pd.read_csv("data/raw/PdM_maint.csv", parse_dates=["datetime"])[["datetime", "machineID"]].drop_duplicates()
    rows = df.merge(m, on=["datetime", "machineID"]).head(300)
    assert len(rows) > 50
    assert (rows.hours_since_maint == 0).all()      # timer resets at maintenance
    assert (rows.volt_std_24h == 0).all()           # rolling window restarts (no pre-reset readings)

def test_AT02_new_machine_states_limits():
    bundle = joblib.load("models/model.joblib")
    new = applicability(999, bundle["train_machines"], 0)
    old = applicability(bundle["train_machines"][0], bundle["train_machines"], 5000)
    assert new["applicable"] is False and "limited" in new["message"]
    assert old["applicable"] is True and "guarantee" in old["message"]

def test_AT03_reduced_capacity_reports_tradeoff():
    b = joblib.load("models/model.joblib"); c = cfg()
    te = load_features(); te = te[(te.datetime >= "2015-11-01") & (te.datetime < "2015-12-01") & te.censoring_flag.eq(0)]
    s = b["rf"].predict_proba(te[b["feats"]])[:, 1]
    res = [schedule(te, s, load_failures(), h, 2) for h in (16, 8, 4, 2)]
    missed = [r["missed"] for r in res]
    assert missed == sorted(missed) and missed[-1] > missed[0]   # fewer hours -> more missed events
    assert all("cost" in r for r in res)

def test_NFR01_no_post_fault_features():
    banned = {"will_fail", "censoring_flag", "fault_date", "failure", "datetime"}
    assert not banned & set(FEATS)

def test_split_is_time_ordered_with_gap():
    tr, va, te = split(load_features(), cfg())
    assert tr.datetime.max() < va.datetime.min() < va.datetime.max() < te.datetime.min()
    assert (va.datetime.min() - tr.datetime.max()) >= pd.Timedelta(hours=24)
