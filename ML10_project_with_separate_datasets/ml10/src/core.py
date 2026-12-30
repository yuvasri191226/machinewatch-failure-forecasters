"""ML-10 core: features, splits, event metrics, inspection scheduler."""
import numpy as np, pandas as pd, yaml

CFG_PATH = "config.yaml"
FEATS = ["volt", "rotate", "pressure", "vibration",
         "volt_mean_24h", "rotate_mean_24h", "pressure_mean_24h", "vibration_mean_24h",
         "volt_std_24h", "rotate_std_24h", "pressure_std_24h", "vibration_std_24h",
         "errors_24h", "hours_since_maint", "age", "operating_hours", "model_code",
         "hours_since_comp1", "hours_since_comp2", "hours_since_comp3", "hours_since_comp4",
         "error1_24h", "error2_24h", "error3_24h", "error4_24h", "error5_24h",
         "volt_change", "rotate_change", "pressure_change", "vibration_change"]
# temperature/load are synthetic random columns: kept in the schema, excluded from models.

def cfg():
    return yaml.safe_load(open(CFG_PATH))

def load_features(path="data/processed/features.csv"):
    df = pd.read_csv(path, parse_dates=["datetime"])
    df["model_code"] = df["model"].str.replace("model", "").astype(int)
    return df.sort_values(["machineID", "datetime"]).reset_index(drop=True)

def load_failures():
    f = pd.read_csv("data/raw/PdM_failures.csv", parse_dates=["datetime"])
    return f[["datetime", "machineID"]].drop_duplicates().reset_index(drop=True)

def split(df, c):
    s = c["split"]
    tr = df[df.datetime < pd.Timestamp(s["train_end"])]
    va = df[(df.datetime >= pd.Timestamp(s["val_start"])) & (df.datetime < pd.Timestamp(s["val_end"]))]
    te = df[df.datetime >= pd.Timestamp(s["test_start"])]
    return tr, va, te

def event_metrics(df, score, thr, fails, horizon):
    """Event-level recall, lead time and false alarms/day for one alert threshold."""
    d = df[["machineID", "datetime"]].copy()
    d["alert"] = np.asarray(score) >= thr
    t0, t1 = d.datetime.min(), d.datetime.max()
    days = max((t1 - t0).days + 1, 1)
    fails = fails[(fails.datetime >= t0) & (fails.datetime <= t1) & fails.machineID.isin(d.machineID.unique())]
    hz = pd.Timedelta(hours=horizon)
    alerts = {m: g.datetime[g.alert].values for m, g in d.groupby("machineID")}
    caught, leads, n_ep, false_ep = 0, [], 0, 0
    for m, t in zip(fails.machineID, fails.datetime):
        a = alerts.get(m, np.array([], dtype="datetime64[ns]"))
        w = a[(a >= (t - hz).to_datetime64()) & (a < t.to_datetime64())]
        if len(w):
            caught += 1
            prev = a[(a >= (t - 7 * hz).to_datetime64()) & (a < t.to_datetime64())][::-1]
            start = prev[0]                      # lead time = start of the unbroken alert run before the fault
            for x in prev[1:]:
                if start - x <= np.timedelta64(horizon, "h"):
                    start = x
                else:
                    break
            leads.append((t.to_datetime64() - start) / np.timedelta64(1, "h"))
    ftimes = {m: g.datetime.values for m, g in fails.groupby("machineID")}
    for m, a in alerts.items():
        if not len(a):
            continue
        cut = np.where(np.diff(a) > np.timedelta64(horizon, "h"))[0] + 1
        for seg in np.split(a, cut):
            n_ep += 1
            ft = ftimes.get(m, np.array([], dtype="datetime64[ns]"))
            hit = ((ft >= seg[0]) & (ft <= seg[-1] + np.timedelta64(horizon, "h"))).any()
            false_ep += 0 if hit else 1
    n = len(fails)
    return {"events": n, "caught": caught, "recall": caught / n if n else 0.0,
            "median_lead_h": float(np.median(leads)) if leads else 0.0,
            "episodes": n_ep, "precision": (n_ep - false_ep) / n_ep if n_ep else 0.0,
            "false_alarms_per_day": false_ep / days}

def pick_threshold(df, score, fails, horizon, max_fa):
    """Lowest threshold whose validation false alarms/day stays within budget."""
    best = None
    for thr in np.unique(np.quantile(score, np.linspace(0.80, 0.9995, 45))):
        m = event_metrics(df, score, thr, fails, horizon)
        if m["false_alarms_per_day"] <= max_fa:
            return float(thr), m
        best = (float(thr), m)
    return best

def schedule(df, score, fails, capacity_h, hours_per_insp, horizon=24, ic=1, mc=25):
    """Each day at 00:00 inspect the top-k riskiest machines (k from technician hours)."""
    k = int(capacity_h // hours_per_insp)
    d = df[["machineID", "datetime"]].copy()
    d["score"] = np.asarray(score)
    d0 = d[d.datetime.dt.hour == 0]
    fails = fails[(fails.datetime >= d.datetime.min()) & (fails.datetime <= d.datetime.max()) & fails.machineID.isin(d.machineID.unique())]
    fday = {(m, t.normalize()) for m, t in zip(fails.machineID, fails.datetime)}
    caught, insp, wasted = 0, 0, 0
    for day, g in d0.groupby(d0.datetime.dt.normalize()):
        top = g.nlargest(k, "score").machineID.tolist() if k else []
        insp += len(top)
        for m in top:
            if (m, day) in fday:
                caught += 1
            else:
                wasted += 1
    n = len(fday)
    return {"capacity_h": capacity_h, "inspections_per_day": k, "failures": n, "caught": caught,
            "missed": n - caught, "recall": caught / n if n else 0.0, "wasted_inspections": wasted,
            "cost": insp * ic + (n - caught) * mc}

def applicability(machine_id, train_machines, n_history_hours, min_hours=24 * 14):
    """AT-02: a machine without enough history gets limits instead of certainty."""
    if machine_id not in train_machines or n_history_hours < min_hours:
        return {"applicable": False, "message": "Applicability limited: no failure history for this machine. Risk is NOT a certain prediction; use manual inspection rules."}
    return {"applicable": True, "message": "Machine has enough history; risk is an estimate, not a guarantee."}
