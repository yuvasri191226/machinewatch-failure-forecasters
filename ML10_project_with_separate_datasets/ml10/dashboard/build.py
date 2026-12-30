"""Embeds reports/results.json and figures into template.html -> index.html (offline replay page)."""
import json, re, base64
r = json.load(open("reports/results.json"))
keep = {k: r[k] for k in ["horizon_h", "machines", "snapshots", "schedule", "cfg", "train_machines", "rows", "fleet", "days"]}
keep["models"] = {n: {"test": {k: round(v, 3) if isinstance(v, float) else v for k, v in m["test"].items()}} for n, m in r["models"].items()}
keep["importance"] = dict(list(r["importance"].items())[:8])
e = r["evidence"]; keep["evidence"] = {k: e[k] for k in ["examples", "ablation_no_errors", "ledger"]}
t = open("dashboard/template.html").read().replace("/*DATA*/null", json.dumps(keep, separators=(",", ":")))
img = lambda m: "data:image/png;base64," + base64.b64encode(open(f"reports/figures/{m.group(1)}.png", "rb").read()).decode()
t = re.sub(r"\{\{IMG:(\w+)\}\}", img, t)
open("dashboard/index.html", "w").write(t); print(len(t))
