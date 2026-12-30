"""Generate report evidence: EDA graphs, fault timeline, feature ledger, error analysis, ablation."""
import sys, os, json, joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
sys.path.insert(0, "src")
from core import *

os.makedirs("reports/figures", exist_ok=True)
c = cfg(); H = c["fault_horizon_hours"]; R = json.load(open("reports/results.json")); B = joblib.load("models/model.joblib")
df = load_features(); fails = load_failures(); df = df[df.censoring_flag == 0]
raw = pd.read_csv("data/raw/PdM_telemetry.csv", parse_dates=["datetime"])
errs = pd.read_csv("data/raw/PdM_errors.csv", parse_dates=["datetime"])
maint = pd.read_csv("data/raw/PdM_maint.csv", parse_dates=["datetime"])
mach = pd.read_csv("data/raw/PdM_machines.csv")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100})
def save(name): plt.tight_layout(); plt.savefig(f"reports/figures/{name}.png", dpi=100); plt.close()

# ---- EDA 1: class imbalance and failures per machine model
fig, ax = plt.subplots(1, 2, figsize=(8, 3.3))
pos, neg = int(df.will_fail.sum()), int((df.will_fail == 0).sum())
ax[0].bar(["No failure in next 24h", "Failure in next 24h"], [neg, pos], color=["#8fb8d8", "#e5484d"]); ax[0].set_yscale("log")
for i, v in enumerate([neg, pos]): ax[0].text(i, v, f"{v:,}\n({v/(pos+neg)*100:.1f}%)", ha="center", va="bottom")
ax[0].set_ylim(1e3, 5e6); ax[0].set_ylabel("Machine-hours (log scale)"); ax[0].set_title("Fig 1a. Severe class imbalance")
fm = fails.merge(mach, on="machineID").groupby("model").size() / mach.groupby("model").size()
ax[1].bar(fm.index, fm.values, color="#f0765f"); ax[1].set_ylabel("Failure events per machine"); ax[1].set_title("Fig 1b. Failures per machine, by model")
save("eda1_imbalance")

# ---- EDA 2: sensors in the 72 h before a fault (z-scores)
S = ["volt", "rotate", "pressure", "vibration"]; Z = raw.copy()
for s in S: Z[s] = (Z[s] - Z[s].mean()) / Z[s].std()
byM = {m: g.reset_index(drop=True) for m, g in Z.groupby("machineID")}; acc = {s: [] for s in S}
for m, t in zip(fails.machineID, fails.datetime):
    g = byM[m]; i = g.datetime.searchsorted(t)
    if i < 72 or i >= len(g) or g.datetime.iloc[i] != t: continue
    for s in S: acc[s].append(g[s].values[i - 72:i + 1])
fig, ax = plt.subplots(figsize=(8, 3.3))
for s, col in zip(S, ["#0a7cff", "#f0765f", "#3fbf8a", "#eab84f"]): ax.plot(np.arange(-72, 1), np.mean(acc[s], axis=0), label=s, color=col)
ax.axvline(0, color="k", ls="--"); ax.set_xlabel("Hours before fault"); ax.set_ylabel("Mean z-score"); ax.legend(ncol=4, frameon=False)
ax.set_title(f"Fig 2. Sensors before a fault ({len(acc['volt'])} events): step shift about 48 h before", fontsize=9); save("eda2_sensors")

# ---- EDA 3: errors as precursors
ea = {m: g.datetime.values for m, g in errs.groupby("machineID")}
hit = np.mean([((ea.get(m, np.array([], dtype="datetime64[ns]")) >= (t - pd.Timedelta(hours=24)).to_datetime64()) & (ea.get(m, np.array([], dtype="datetime64[ns]")) < t.to_datetime64())).any() for m, t in zip(fails.machineID, fails.datetime)])
base = float((df[df.will_fail == 0].errors_24h > 0).mean())
fig, ax = plt.subplots(figsize=(5.5, 3.3)); ax.bar(["Before a fault", "Any normal hour"], [hit * 100, base * 100], color=["#e5484d", "#8fb8d8"])
for i, v in enumerate([hit * 100, base * 100]): ax.text(i, v + 1, f"{v:.1f}%", ha="center")
ax.set_ylabel("% with at least 1 error in previous 24h"); ax.set_ylim(0, 110); ax.set_title("Fig 3. Errors are a strong precursor"); save("eda3_errors")

# ---- Fault-label timeline for one machine
te0 = pd.Timestamp(c["split"]["test_start"]); wh = c["withheld_machines"]
tf = fails[(fails.datetime >= te0) & (fails.datetime < te0 + pd.Timedelta(days=30)) & ~fails.machineID.isin(wh)]
m0 = int(tf.machineID.value_counts().index[0]); w = df[(df.machineID == m0) & (df.datetime >= te0) & (df.datetime < te0 + pd.Timedelta(days=30))].copy()
w["score"] = B["rf"].predict_proba(w[B["feats"]])[:, 1]; ft = fails[(fails.machineID == m0) & fails.datetime.between(w.datetime.min(), w.datetime.max())].datetime
mt = maint[(maint.machineID == m0) & maint.datetime.between(w.datetime.min(), w.datetime.max())].datetime.unique()
fig, ax = plt.subplots(3, 1, figsize=(8, 5.6), sharex=True)
ax[0].plot(w.datetime, w.vibration_mean_24h, color="#0a7cff"); ax[0].set_ylabel("Vibration (24h mean)")
ax[1].step(w.datetime, w.errors_24h, color="#f0765f"); ax[1].set_ylabel("Errors, last 24h")
ax[2].plot(w.datetime, w.score, color="#3fbf8a"); ax[2].axhline(B["thr"], color="k", ls=":", label="alert threshold"); ax[2].set_ylabel("Risk score")
run = (w.will_fail.diff().fillna(w.will_fail.iloc[0]) != 0).cumsum()
for _, g in w[w.will_fail == 1].groupby(run):
    for a in ax: a.axvspan(g.datetime.min(), g.datetime.max(), color="#e5484d", alpha=.15)
for a in ax:
    for t in ft: a.axvline(t, color="#e5484d", lw=1.8)
    for t in mt: a.axvline(pd.Timestamp(t), color="grey", ls="--", lw=.8)
ax[0].plot([], [], color="#e5484d", label="Fault"); ax[0].plot([], [], "--", color="grey", label="Maintenance (resets readings)"); ax[0].fill_between([], [], color="#e5484d", alpha=.15, label="At-risk window (label = 1, 24h before fault)"); ax[0].legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.35), fontsize=8)
ax[2].legend(frameon=False, loc="upper left"); ax[0].set_title(f"Fig 4. Fault-label timeline, machine {m0}, Nov 2015", pad=34); save("timeline")

# ---- Error analysis on the test period
tr, va, te = split(df, c); te = te[~te.machineID.isin(wh)].copy(); va = va[~va.machineID.isin(wh)]; tr = tr[~tr.machineID.isin(wh)]
te["rf"] = B["rf"].predict_proba(te[B["feats"]])[:, 1]; thr = B["thr"]
z = lambda s: (s - tr[s.name].mean()) / tr[s.name].std()
te["bl"] = (z(te.hours_since_maint) + z(te.age)).values; bthr = R["models"]["Usage-age baseline"]["threshold"]
eps = []
for m, g in te[te.rf >= thr].groupby("machineID"):
    g = g.reset_index(drop=True); a = g.datetime.values; cut = np.where(np.diff(a) > np.timedelta64(H, "h"))[0] + 1
    for lo, hi in zip([0] + list(cut), list(cut) + [len(g)]):
        seg = g.iloc[lo:hi]
        ft_m = fails[fails.machineID == m].datetime.values
        ok = ((ft_m >= seg.datetime.min().to_datetime64()) & (ft_m <= (seg.datetime.max() + pd.Timedelta(hours=H)).to_datetime64())).any()
        eps.append({"m": int(m), "start": seg.datetime.min(), "end": seg.datetime.max(), "peak": float(seg.rf.max()), "true": bool(ok), "row": seg.loc[seg.rf.idxmax()]})
false_eps = sorted([e for e in eps if not e["true"]], key=lambda e: -e["peak"])
ex = []
def snap(r): return {k: round(float(r[k]), 1) for k in ["errors_24h", "hours_since_maint", "vibration_mean_24h", "volt_mean_24h"]}
for e in false_eps[:2]:
    nxt = fails[(fails.machineID == e["m"]) & (fails.datetime > e["end"])].datetime
    days = round((nxt.min() - e["end"]).total_seconds() / 86400, 1) if len(nxt) else None
    ex.append({"type": "False alarm (random forest)", "machine": e["m"], "time": str(e["row"].datetime), "score": round(e["peak"], 3), "features": snap(e["row"]),
               "what_happened": f"No fault within {H}h" + (f"; next fault only {days} days later" if days else "; no later fault in data"),
               "why": f"{int(e['row'].errors_24h)} errors in 24h looked like a pre-fault burst, but error bursts do not always end in a fault. This costs one unnecessary inspection."})
tw = fails[(fails.datetime >= te0) & ~fails.machineID.isin(wh)]; miss = None; best = 9
for m, t in zip(tw.machineID, tw.datetime):
    g = te[(te.machineID == m) & (te.datetime >= t - pd.Timedelta(hours=H)) & (te.datetime < t)]
    if len(g) and (g.bl >= bthr).sum() == 0 and g.rf.max() >= thr and g.bl.max() < best: best, miss = g.bl.max(), (m, t, g)
if miss:
    m, t, g = miss; r = g.loc[g.rf.idxmax()]
    ex.append({"type": "Missed fault (usage-age baseline)", "machine": int(m), "time": str(t), "score": round(float(g.rf.max()), 3), "features": snap(r),
               "what_happened": f"Fault at {t}. Baseline never alerted; random forest alerted ({int(r.errors_24h)} errors in 24h).",
               "why": "Baseline only sees time since service and machine age, so a recently serviced machine looks safe even when errors pile up."})
by = {}
for k in sorted(mach.model.unique()):
    ids = mach[mach.model == k].machineID; p = te[te.machineID.isin(ids)]
    by[k] = {kk: round(v, 3) if isinstance(v, float) else v for kk, v in event_metrics(p, p.rf, thr, fails, H).items()}
# ablation: remove all error features
noerr = [f for f in B["feats"] if "error" not in f]; rng_ = c["seed"]
trs = pd.concat([tr[tr.will_fail == 1], tr[tr.will_fail == 0].sample(frac=0.12, random_state=rng_)])
rf2 = RandomForestClassifier(n_estimators=80, max_depth=10, min_samples_leaf=40, class_weight="balanced_subsample", n_jobs=-1, random_state=rng_).fit(trs[noerr], trs.will_fail)
thr2, _ = pick_threshold(va, rf2.predict_proba(va[noerr])[:, 1], fails, H, c["max_false_alarms_per_day"])
abl = {k: round(v, 3) if isinstance(v, float) else v for k, v in event_metrics(te, rf2.predict_proba(te[noerr])[:, 1], thr2, fails, H).items()}
# figure: error examples
fig, axs = plt.subplots(1, len(ex), figsize=(8, 2.9), sharey=True)
for a, e in zip(np.atleast_1d(axs), ex):
    t = pd.Timestamp(e["time"]); g = te[(te.machineID == e["machine"]) & te.datetime.between(t - pd.Timedelta(hours=48), t + pd.Timedelta(hours=48))]
    a.plot(g.datetime, g.rf, color="#3fbf8a", label="RF score"); a.plot(g.datetime, 1 / (1 + np.exp(-g.bl.values)), color="#8fb8d8", label="Baseline (scaled)")
    a.axhline(thr, color="k", ls=":"); a.set_title(f"{e['type']}\nmachine {e['machine']}", fontsize=7); a.tick_params(axis="x", labelrotation=45, labelsize=7)
    for f in fails[(fails.machineID == e["machine"]) & fails.datetime.between(g.datetime.min(), g.datetime.max())].datetime: a.axvline(f, color="#e5484d", lw=2)
np.atleast_1d(axs)[0].legend(fontsize=7, frameon=False); plt.suptitle("Fig 5. Error examples (red line = real fault, dotted = alert threshold)", fontsize=9); save("error_examples")

# ---- Feature availability ledger
L = [("volt, rotate, pressure, vibration", "PdM_telemetry", "Reading at hour t", "Yes", "Yes"),
     ("*_mean_24h, *_std_24h", "PdM_telemetry", "Window t-23h..t, restarts after maintenance", "Yes", "Yes"),
     ("*_change (3h mean minus 24h mean)", "PdM_telemetry", "Windows ending at t", "Yes", "Yes"),
     ("errors_24h, error1..5_24h", "PdM_errors", "Errors in t-23h..t", "Yes", "Yes (strong precursor in this simulated data)"),
     ("hours_since_maint, hours_since_comp1..4", "PdM_maint", "Last maintenance at or before t", "Yes", "Yes"),
     ("age, model_code", "PdM_machines", "Static machine info", "Yes", "Yes"),
     ("operating_hours", "PdM_telemetry", "Row count up to t (assumes machine always runs)", "Yes", "Yes"),
     ("load, temperature", "Synthetic (seed 42)", "Random numbers", "n/a", "No (random, no signal)"),
     ("will_fail", "PdM_failures", "Failure in (t, t+24h]", "NO: future", "No (target only)"),
     ("fault_date / failure time", "PdM_failures", "After the fault", "NO: post-fault", "No (NFR-01)"),
     ("censoring_flag", "Derived", "Last 24h of data, label unknown", "NO: uses data end", "No (rows dropped from scoring)")]
led = pd.DataFrame(L, columns=["Feature", "Source", "Window / when known", "Known at prediction time?", "Used in model?"]); led.to_csv("reports/feature_ledger.csv", index=False)
open("reports/feature_ledger.md", "w").write("# Feature availability ledger\n\n" + led.to_markdown(index=False) if hasattr(led, "to_markdown") else led.to_string())
# ---- results table + evidence json
rows = []
for n, v in R["models"].items():
    t = v["test"]; rows.append({"Model": n, "Threshold": round(v["threshold"], 4), "Hourly PR-AUC": round(v["pr_auc_hourly"], 3), "Events": t["events"], "Caught": t["caught"], "Event recall": round(t["recall"], 3), "Alert precision": round(t["precision"], 3), "False alarms/day": round(t["false_alarms_per_day"], 2), "Median lead (h)": t["median_lead_h"]})
pd.DataFrame(rows).to_csv("reports/results_table.csv", index=False)
R["evidence"] = {"examples": ex, "by_model": by, "ablation_no_errors": abl, "timeline_machine": m0, "ledger": led.values.tolist(), "error_precursor_pct": round(hit * 100, 1), "normal_error_pct": round(base * 100, 1), "n_events_eda": len(acc["volt"])}
json.dump(R, open("reports/results.json", "w"), indent=1)
open("reports/error_analysis.md", "w").write("# Error analysis\n" + "".join(f"\n## {i+1}. {e['type']} (machine {e['machine']}, {e['time']})\n- Score {e['score']}; features {e['features']}\n- {e['what_happened']}\n- Why: {e['why']}\n" for i, e in enumerate(ex)) + f"\n## By machine model (random forest, test)\n{json.dumps(by)}\n\n## Ablation: no error features\n{json.dumps(abl)}\n")
print(len(ex), "examples;", "ablation:", abl, "\nby model:", {k: (v['events'], v['recall']) for k, v in by.items()}, "\nerrors before fault %", round(hit*100,1), "normal %", round(base*100,1))
