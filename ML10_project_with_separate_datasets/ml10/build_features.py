"""Build data/processed/features.csv from the Kaggle Azure PdM files in data/raw/.
Every feature at time t uses only data up to and including t (no future / post-fault data)."""
import numpy as np
import pandas as pd

HORIZON = 24  # hours; change to your mentor's value

def load(name):
    path = f"data/raw/PdM_{name}.csv"
    return pd.read_csv(path) if name == "machines" else pd.read_csv(path, parse_dates=["datetime"])

df = load("telemetry").sort_values(["machineID", "datetime"]).reset_index(drop=True)

# Synthetic columns (random; disclose these rules in the report)
rng = np.random.default_rng(42)
df["load"] = rng.uniform(40, 90, len(df)).round(1)
df["temperature"] = (35 + 0.4 * df["load"] + rng.normal(0, 2, len(df))).round(1)
df["operating_hours"] = df.groupby("machineID").cumcount() + 1

# Hours since last maintenance (any component) and since each component's last replacement
maint = load("maint")
m = maint[["datetime", "machineID"]].drop_duplicates()
m["last_maint"] = m["datetime"]
df = pd.merge_asof(df.sort_values("datetime"), m.sort_values("datetime"), on="datetime", by="machineID")
df["hours_since_maint"] = (df["datetime"] - df["last_maint"]).dt.total_seconds() / 3600
for c in ["comp1", "comp2", "comp3", "comp4"]:
    mc = maint[maint.comp == c][["datetime", "machineID"]].drop_duplicates()
    mc["t"] = mc["datetime"]
    df = pd.merge_asof(df.sort_values("datetime"), mc.sort_values("datetime"), on="datetime", by="machineID")
    df[f"hours_since_{c}"] = (df["datetime"] - df.pop("t")).dt.total_seconds() / 3600
    df[f"hours_since_{c}"] = df[f"hours_since_{c}"].fillna(df[f"hours_since_{c}"].max())
df = df.sort_values(["machineID", "datetime"]).reset_index(drop=True)

# Rolling stats that restart after every maintenance (AT-01) and short-term change (3h vs 24h)
keys = [df["machineID"], df["last_maint"]]
for col in ["volt", "rotate", "pressure", "vibration"]:
    g = df.groupby(keys, dropna=False)[col]
    r24, r3 = g.rolling(24, min_periods=1), g.rolling(3, min_periods=1)
    df[f"{col}_mean_24h"] = r24.mean().reset_index(level=[0, 1], drop=True)
    df[f"{col}_std_24h"] = r24.std().reset_index(level=[0, 1], drop=True).fillna(0)
    df[f"{col}_change"] = r3.mean().reset_index(level=[0, 1], drop=True) - df[f"{col}_mean_24h"]

# Errors in the last 24 hours: total and by type
errors = load("errors")
def roll_errors(sub, name):
    n = sub.groupby(["machineID", "datetime"]).size().rename("n")
    tmp = df[["machineID", "datetime"]].join(n, on=["machineID", "datetime"]).fillna({"n": 0})
    df[name] = tmp.groupby("machineID")["n"].rolling(24, min_periods=1).sum().reset_index(level=0, drop=True)
roll_errors(errors, "errors_24h")
for e in ["error1", "error2", "error3", "error4", "error5"]:
    roll_errors(errors[errors.errorID == e], f"{e}_24h")

df = df.merge(load("machines"), on="machineID", how="left")

# Label: failure in the next HORIZON hours (current hour excluded)
fail = load("failures")[["datetime", "machineID"]].drop_duplicates()
fail["next_failure"] = fail["datetime"]
df = pd.merge_asof(df.sort_values("datetime"), fail.sort_values("datetime"), on="datetime", by="machineID",
                   direction="forward", allow_exact_matches=False)
gap = (df["next_failure"] - df["datetime"]).dt.total_seconds() / 3600
df["will_fail"] = (gap <= HORIZON).astype(int)

# Censored: too close to the end of the data to know the answer
near_end = (df["datetime"].max() - df["datetime"]).dt.total_seconds() / 3600 < HORIZON
df["censoring_flag"] = (near_end & (df["will_fail"] == 0)).astype(int)

df = df.drop(columns=["last_maint", "next_failure"]).sort_values(["machineID", "datetime"])
df.to_csv("data/processed/features.csv", index=False)
print(df.shape, "failure %:", round(df["will_fail"].mean() * 100, 2), "censored:", int(df["censoring_flag"].sum()))
print("NaN columns:", df.isnull().sum()[lambda s: s > 0].to_dict())
