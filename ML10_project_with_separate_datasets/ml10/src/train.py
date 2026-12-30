"""Train baseline + models, evaluate on time-ordered split, simulate scheduling, export results."""
import json, time, joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score
from core import *

c = cfg(); H = c["fault_horizon_hours"]; rng = np.random.default_rng(c["seed"])
df = load_features(); fails = load_failures()
df = df[df.censoring_flag == 0]
tr, va, te = split(df, c)
wh = c["withheld_machines"]
tr = tr[~tr.machineID.isin(wh)]
te_main, te_held = te[~te.machineID.isin(wh)], te[te.machineID.isin(wh)]
va = va[~va.machineID.isin(wh)]
# Subsample negatives for training speed (all positives kept)
trs = pd.concat([tr[tr.will_fail == 1], tr[tr.will_fail == 0].sample(frac=0.12, random_state=c["seed"])])
mu, sd = tr[FEATS].mean(), tr[FEATS].std().replace(0, 1)

class Baseline:  # usage-age baseline: hours since service + machine age
    def predict(self, d):
        z = lambda s: (s - tr[s.name].mean()) / tr[s.name].std()
        return (z(d["hours_since_maint"]) + z(d["age"])).values
lr = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=300, C=0.5))
rf = RandomForestClassifier(n_estimators=120, max_depth=10, min_samples_leaf=40, class_weight="balanced_subsample", n_jobs=-1, random_state=c["seed"])
gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_depth=6, class_weight="balanced", random_state=c["seed"])
t = time.time(); lr.fit(trs[FEATS], trs.will_fail); rf.fit(trs[FEATS], trs.will_fail); gb.fit(trs[FEATS], trs.will_fail)
scorers = {"Usage-age baseline": Baseline().predict,
           "Logistic Regression": lambda d: lr.predict_proba(d[FEATS])[:, 1],
           "Random Forest": lambda d: rf.predict_proba(d[FEATS])[:, 1],
           "Gradient Boosting": lambda d: gb.predict_proba(d[FEATS])[:, 1]}

results, thr_used, cal = {}, {}, {}
for name, fn in scorers.items():
    sv = fn(va); thr, mv = pick_threshold(va, sv, fails, H, c["max_false_alarms_per_day"])
    thr_used[name] = thr
    row = {"threshold": thr, "pr_auc_hourly": float(average_precision_score(te_main.will_fail, fn(te_main)))}
    for tag, part in [("test", te_main), ("heldout_machines", te_held)]:
        row[tag] = event_metrics(part, fn(part), thr, fails, H)
    results[name] = row
    print(name, json.dumps(row["test"]))
# calibrated probability (confidence) for the best model
iso = IsotonicRegression(out_of_bounds="clip").fit(rf.predict_proba(va[FEATS])[:, 1], va.will_fail)
joblib.dump({"rf": rf, "iso": iso, "feats": FEATS, "thr": thr_used["Random Forest"], "mu": mu, "sd": sd,
             "train_machines": sorted(tr.machineID.unique().tolist()), "version": "ml10-rf-v1"}, "models/model.joblib")

# Inspection scheduling (AT-03): fewer technician hours -> more missed events
srf = rf.predict_proba(te_main[FEATS])[:, 1]
sched = [schedule(te_main, srf, fails, h, c["hours_per_inspection"], H, c["inspection_cost"], c["missed_failure_cost"]) for h in [16, 8, 4, 2]]
rand = []
for s in sched:
    k = s["inspections_per_day"]; rand.append(round(s["failures"] * k / te_main.machineID.nunique(), 1))
for s, r in zip(sched, rand): s["random_expected_caught"] = r

# Key factors: global importance + latest snapshots
imp = dict(sorted(zip(FEATS, rf.feature_importances_.round(4).tolist()), key=lambda x: -x[1]))
days = sorted(te_main[te_main.datetime.dt.hour == 0].datetime.dt.normalize().unique())[-6:-1]
snaps, fleet = {}, {}
for day in days:
    g = te_main[te_main.datetime == day].copy()
    g["risk"] = iso.predict(rf.predict_proba(g[FEATS])[:, 1])
    g["raw"] = rf.predict_proba(g[FEATS])[:, 1]
    fleet[str(pd.Timestamp(day).date())] = {int(m): round(float(x), 3) for m, x in zip(g.machineID, g.risk)}
    rows = []
    for _, r in g.nlargest(8, "risk").iterrows():
        z = ((r[FEATS] - mu) / sd).astype(float) * pd.Series(rf.feature_importances_, FEATS)
        fac = [f for f in z.sort_values(ascending=False).index[:3]]
        nf = fails[(fails.machineID == r.machineID) & (fails.datetime >= day) & (fails.datetime < day + pd.Timedelta(hours=H))]
        rows.append({"machine": int(r.machineID), "risk": round(float(r.risk), 3), "alert": bool(r.raw >= thr_used["Random Forest"]),
                     "factors": fac, "failed_next_24h": bool(len(nf))})
    snaps[str(pd.Timestamp(day).date())] = rows
out = {"fleet": fleet, "days": int(te_main.datetime.dt.normalize().nunique()), "horizon_h": H, "rows": {"train": len(tr), "val": len(va), "test": len(te_main)},
       "machines": int(df.machineID.nunique()), "failure_events": len(fails), "pos_rate_pct": round(float(df.will_fail.mean() * 100), 2),
       "models": results, "schedule": sched, "importance": imp, "snapshots": snaps,
       "train_machines": c and sorted(tr.machineID.unique().tolist()), "withheld": wh,
       "cfg": {k: c[k] for k in ["technician_hours_per_day", "hours_per_inspection", "max_false_alarms_per_day"]}}
json.dump(out, open("reports/results.json", "w"), indent=1)
open("reports/experiment_log.md", "w").write(f"# Experiment log\n- seed {c['seed']}, horizon {H}h, split {c['split']}\n- train rows (neg 12% subsample) {len(trs)}, models: baseline, LR(balanced), RF(120 trees, depth 10), HistGradientBoosting(200 iter)\n- thresholds chosen on validation for <= {c['max_false_alarms_per_day']} false alarms/day: {thr_used}\n- runtime {time.time()-t:.0f}s\n")
print("done", round(time.time() - t))
