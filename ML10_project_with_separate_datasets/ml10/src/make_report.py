"""Build reports/final_report.pdf from results.json and figures."""
import json, re, pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
R = json.load(open("reports/results.json")); E = R["evidence"]; M = R["models"]; S = R["schedule"]
RF, BL, LR, GB = M["Random Forest"]["test"], M["Usage-age baseline"]["test"], M["Logistic Regression"]["test"], M["Gradient Boosting"]["test"]
pc = lambda x: f"{x*100:.0f}%"
ss = getSampleStyleSheet(); B = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13.5); H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=15, textColor=colors.HexColor("#0b1b33")); H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=11.5)
C = ParagraphStyle("c", parent=B, fontSize=8, textColor=colors.grey); T = ParagraphStyle("t", parent=B, fontSize=8, leading=10)
REC = []
STY = {id(H1): "h1", id(H2): "h2", id(C): "cap"}
def PB(): REC.append({"t": "pb"}); return PageBreak()
def P(t, s=B):
    if s is not T: REC.append({"t": "title" if s.name == "tt" else STY.get(id(s), "p"), "x": t})
    return Paragraph(t, s)
def tbl(rows, widths=None, head=True):
    REC.append({"t": "table", "rows": [[str(x) for x in r_] for r_ in rows], "widths": list(widths) if widths else None, "head": head})
    t = Table([[P(str(x), T) for x in r] for r in rows], colWidths=widths, repeatRows=1 if head else 0)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0b1b33") if head else colors.white), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#c8d3e0")), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    if head:
        for i in range(len(rows[0])): t._cellvalues[0][i] = Paragraph(f'<font color="white">{rows[0][i]}</font>', T)
    return t
def fig(name, w=6.2): 
    from PIL import Image as PI
    iw, ih = PI.open(f"reports/figures/{name}.png").size; REC.append({"t": "img", "name": name, "w": w, "ar": ih / iw}); return Image(f"reports/figures/{name}.png", w * inch, w * inch * ih / iw)

abstract = (f"This project builds a Workshop Machine Failure Forecaster that warns a small maintenance team about equipment faults likely within the next {R['horizon_h']} operating hours. "
 f"It uses the public Kaggle Azure Predictive Maintenance dataset: hourly voltage, rotation, pressure and vibration readings, error logs, maintenance records and {R['failure_events']} fault events for {R['machines']} machines. "
 f"Because faults are rare, about {R['pos_rate_pct']} percent of machine-hours, we define the event horizon, treat maintenance as a reset boundary and mark the final hours of data as censored. "
 f"A usage-age baseline is compared with logistic regression, a random forest and gradient boosting using a strict time-ordered split and held-out machines. "
 f"Models are judged on event-level recall, lead time and false alarms per day instead of accuracy. On the November and December test period the random forest caught {RF['caught']} of {RF['events']} faults with {RF['false_alarms_per_day']:.1f} false alarms per day, while the baseline caught {pc(BL['recall'])}. "
 f"A scheduling simulation shows that cutting technician time from 16 to 2 hours per day raises missed faults from {S[0]['missed']} to {S[3]['missed']}. "
 "A dashboard shows alerts, confidence and key factors, with human override, an audit log and offline replay. The data is simulated, so real performance will be lower. The system recommends inspection only.")
nw = len(abstract.split()); assert 150 <= nw <= 200, nw
st = []
st += [P("Workshop Machine Failure Forecaster", ParagraphStyle("tt", parent=ss["Title"], fontSize=24)), P("Project code ML-10 | Predictive Maintenance + Uncertainty | Cybernaut EdTech student project", B), Spacer(1, 8),
       tbl([["Student / team", "YUVASRI S | Team No 5"], ["Mentor", "SUGUMAR"], ["Date", "December 2026"], ["Repository", "[Fill in: GitHub repo link]"]], [1.6 * inch, 4.6 * inch], head=False), Spacer(1, 10),
       P("1. Cover and abstract", H1), P(f"<b>Abstract</b> ({nw} words). " + abstract), PB()]
st += [P("2. Problem and objectives", H1),
 P("<b>Local problem.</b> A workshop has several training machines that share usage counters, vibration and temperature-style sensor streams. Faults are rare, spare parts are limited and maintenance resets the readings. The maintenance team has limited technician hours, so every unnecessary inspection has a cost and every missed fault is also costly."),
 P("<b>Question.</b> Can a maintenance team warn of near-term equipment faults while accounting for severe class imbalance, sensor gaps and the cost of unnecessary inspection?"),
 P("<b>Measurable outcomes.</b> (1) Define horizon, reset and at-risk examples (FR-01). (2) Compare a usage-age baseline, a classification model and another method (FR-02). (3) Report event-level recall, lead time and false alarms per day on a time-ordered and machine-held-out test (FR-03). (4) Simulate inspection scheduling under limited technician hours (FR-04). (5) Show alerts with lead time, confidence and key factors (FR-05)."),
 P("<b>Scope.</b> Predict a fault within a defined future operating-hours window, compare alert policies and explain uncertainty. <b>Exclusions.</b> Automatic shutdown and any machinery control. <b>Stakeholders.</b> Maintenance technicians, the workshop supervisor, the mentor and the students."),
 P("Requirement to test traceability", H2),
 tbl([["Requirement", "Implementation", "Evidence"], ["FR-01", "build_features.py (label, censoring, resets)", "Fig 4, ledger, test AT-01"], ["FR-02", "src/train.py: 4 methods", "Table 1"], ["FR-03", "core.split, event_metrics", "Table 1, held-out machines"], ["FR-04", "core.schedule", "Table 2, test AT-03"], ["FR-05", "dashboard and app", "Dashboard screenshots [add]"], ["NFR-01", "core.FEATS, ledger", "test_NFR01, Table 4"], ["NFR-02", "UI text, Section 7", "Safety panel"], ["NFR-03", "override, audit log, replay mode", "Dashboard, app"], ["AT-02", "core.applicability", "test_AT02"]], [1.0 * inch, 2.7 * inch, 2.5 * inch]),
 Spacer(1, 8), P("3. Literature and sources", H1),
 P("[1] Jardine, A. K. S., Lin, D. and Banjevic, D. (2006). A review on machinery diagnostics and prognostics implementing condition-based maintenance. <i>Mechanical Systems and Signal Processing</i>, 20(7), 1483-1510.<br/>"
   "[2] Breiman, L. (2001). Random forests. <i>Machine Learning</i>, 45(1), 5-32.<br/>"
   "[3] Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. <i>Journal of Machine Learning Research</i>, 12, 2825-2830.<br/>"
   "[4] Saito, T. and Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. <i>PLoS ONE</i>, 10(3), e0118432.<br/>"
   "[5] Kaufman, S., Rosset, S., Perlich, C. and Stitelman, O. (2012). Leakage in data mining: formulation, detection, and avoidance. <i>ACM Transactions on Knowledge Discovery from Data</i>, 6(4), 15.<br/>"
   "[6] Kaggle: Microsoft Azure Predictive Maintenance dataset (uploaded by arnabbiswas1)."),
 P("<b>Dataset licence and permission statement.</b> The data comes from the public Kaggle dataset above and is used only for educational, non-commercial coursework. [Fill in: copy the exact licence text from the Kaggle dataset page before submission.] The raw files in data/raw were never modified. The dataset is simulated and contains no personal data.", B), PB()]
st += [P("4. Data and EDA", H1),
 P(f"<b>Schema.</b> PdM_telemetry (datetime, machineID, volt, rotate, pressure, vibration), PdM_machines (model, age), PdM_errors (errorID), PdM_failures (failure component) and PdM_maint (component replaced). SRS fields map as: machine_id = machineID, timestamp = datetime, operating_hours = hourly row count (assumes the machine always runs), vibration = vibration, maintenance_event = PdM_maint, fault_date = PdM_failures, censoring_flag = derived. The SRS fields temperature and load are not in the dataset; they were generated as random synthetic columns (seed 42), are unrelated to faults and are excluded from every model."),
 P(f"<b>Statistics.</b> {R['rows']['train']+R['rows']['val']+R['rows']['test']:,} modelled machine-hours across {R['machines']} machines, {R['failure_events']} fault events, {R['pos_rate_pct']}% of hours labelled at-risk."),
 P("<b>Cleaning log.</b> (1) Raw files unchanged. (2) No missing values were found in any file. (3) Duplicate failure rows at the same time were merged. (4) The last 24 hours of data cannot be labelled and are flagged as censored and removed from scoring. (5) Rolling features restart after each maintenance event. (6) To test sensor-gap handling the pipeline can be run on a copy with removed readings."),
 fig("eda1_imbalance"), P("Fig 1. Left: severe class imbalance, so accuracy would be meaningless. Right: failure events per machine are similar across machine models.", C), fig("eda2_sensors", 5.8),
 P("Fig 2. Average z-scored sensors in the 72 hours before a fault. In this simulated data volt, pressure and vibration rise and rotation falls in one step about 48 hours before the fault, so sensor shifts are a strong early signal.", C), fig("eda3_errors", 4.2),
 P(f"Fig 3. {E['error_precursor_pct']}% of faults have at least one error in the previous 24 hours, against {E['normal_error_pct']}% of normal hours. Errors are a strong precursor in this simulated dataset.", C), PB()]
st += [P("5. Design and methods", H1),
 P("<b>Architecture.</b> Raw CSV files -> build_features.py (features, label, censoring) -> data/processed/features.csv -> src/train.py (split, 4 methods, threshold selection, calibration, scheduler) -> models/model.joblib and reports/results.json -> dashboard (offline replay) and Streamlit app (CSV scoring, override, audit log)."),
 P(f"<b>Event horizon and label.</b> A row at hour t is at-risk if a fault occurs in (t, t+{R['horizon_h']}h]. The current hour is excluded so a fault hour never labels itself. Maintenance resets timers and rolling windows (AT-01). The final {R['horizon_h']} hours are censored."),
 P("<b>Train / test strategy.</b> Time-ordered: train Jan to 30 Aug, validation 1 Sep to 29 Oct, test from 1 Nov, leaving a one-day gap at each boundary so labels never cross a split. Four machines are held out of training and validation entirely."),
 P("<b>Baseline and models.</b> The usage-age baseline scores z(hours since maintenance) + z(machine age). Logistic regression gives an interpretable linear model. Random forest handles non-linear interactions and gives feature importance. Gradient boosting is a stronger tabular alternative. Training uses all positives and 12% of negatives with class weights. Alert thresholds are chosen on validation as the lowest threshold that keeps false alarms below a fleet budget of 2 per day, and random-forest scores are calibrated with isotonic regression to give a confidence value."),
 P("<b>Scheduler.</b> Each day at 00:00 machines are ranked by risk and the top k are inspected, where k = technician hours / hours per inspection. Cost = inspections x 1 + missed faults x 25 (cost units, editable in config.yaml)."),
 fig("timeline", 6.0), P("Fig 4. Fault-label timeline for one machine: shaded areas are the 24 hours before a fault (label = 1). The risk score rises inside the window and falls after the fault.", C),
 P("Feature availability ledger", H2), tbl([["Feature", "Source", "Window / when known", "Known at prediction time?", "Used in model?"]] + E["ledger"], [1.5 * inch, 0.9 * inch, 1.7 * inch, 1.0 * inch, 1.1 * inch]), PB()]
rows = [["Model", "Threshold", "Event recall", "Caught", "Alert precision", "False alarms/day", "Hourly PR-AUC"]] + [[n, f"{v['threshold']:.4f}", pc(v["test"]["recall"]), f"{v['test']['caught']}/{v['test']['events']}", pc(v["test"]["precision"]), f"{v['test']['false_alarms_per_day']:.2f}", f"{v['pr_auc_hourly']:.2f}"] for n, v in M.items()]
srow = [["Technician hours/day", "Inspections/day", "Caught", "Missed", "Recall", "Random picking (expected caught)", "Cost units"]] + [[s["capacity_h"], s["inspections_per_day"], f"{s['caught']}/{s['failures']}", s["missed"], pc(s["recall"]), s["random_expected_caught"], s["cost"]] for s in S]
ex = E["examples"]; ab = E["ablation_no_errors"]; bm = E["by_model"]
st += [P("6. Results and experiments", H1), P("<b>Table 1. Model comparison on the test period (Nov-Dec, 96 machines).</b>"), tbl(rows),
 P(f"The baseline catches only {pc(BL['recall'])} of faults. The three learned models catch all {RF['events']} faults with about 1.4 to 1.6 false alarms per day. Lead time is measured from the start of the unbroken alert run to the fault and is {RF['median_lead_h']:.0f} hours for the learned models because alerts start as the at-risk window opens; the baseline's 168 hours only reflects that it alerts almost continuously."),
 P("<b>Table 2. Inspection scheduling with reduced technician capacity (AT-03).</b>"), tbl(srow),
 P(f"With 16 hours a day no fault is missed. At 8 hours {S[1]['missed']} are missed, at 4 hours {S[2]['missed']} and at 2 hours {S[3]['missed']}. Risk-based picking beats random picking at every capacity."),
 P("<b>Table 3. Held-out evidence.</b> Held-out machines had only 3 faults (all caught by the learned models), so this result is indicative only. By machine model, recall was " + ", ".join(f"{k}: {pc(v['recall'])} of {v['events']}" for k, v in bm.items()) + f". <b>Ablation:</b> removing all error features still gives {pc(ab['recall'])} recall ({ab['caught']}/{ab['events']}) with {ab['false_alarms_per_day']:.2f} false alarms/day, so the dataset is easy for several signals (the sensor step shift about 48 hours before faults, maintenance timers), not only errors."),
 P("<b>Table 4. Acceptance tests (pytest log in reports/test_log.txt).</b>"), tbl([["Case", "Condition", "Result"], ["AT-01", "Maintenance resets readings", "Pass: timer and rolling window restart"], ["AT-02", "New machine, no history", "Pass: applicability limits stated, not certainty"], ["AT-03", "Technician capacity reduced", "Pass: missed faults rise, cost reported"], ["NFR-01", "No post-fault features", "Pass"], ["Split", "Time-ordered with gap", "Pass"]], [0.8 * inch, 2.4 * inch, 3.0 * inch]), Spacer(1, 6),
 P("<b>Error analysis: three examples.</b>")]
for i, e in enumerate(ex, 1): st.append(P(f"<b>{i}. {e['type']}, machine {e['machine']}, {e['time']}.</b> Score {e['score']}; features {e['features']}. {e['what_happened']} <i>Why:</i> {e['why']}"))
st += [fig("error_examples", 6.2), P("Fig 5. The three error examples.", C), PB(), P("7. Safety and limitations", H1)]
for t in ["<b>Privacy.</b> The data contains no personal information. The audit log stores only a user label, time and machine.",
          "<b>Data suitability.</b> The data is simulated. Errors are a strong precursor, sensors shift in a clean step about 48 hours before every fault, and the dataset is easy, so scores of near 100% recall will not transfer to real machines. Real use needs validation on the workshop's own logs.",
          "<b>Failures and confidence.</b> False alarms cost about 1.5 inspections per day for the fleet. Risk values are calibrated estimates, not certainties. A machine with no history triggers an applicability warning (AT-02).",
          "<b>Known constraints.</b> operating_hours assumes the machine always runs. Temperature and load are synthetic and unused. Only 3 faults fall on held-out machines. Lead time is bounded by the 24-hour label window. The login on the dashboard is a front-end demo, not real security.",
          "<b>No guarantee.</b> The system recommends inspection only and never controls machinery. It does not claim that any physical failure is prevented. A human can override every alert."]: st.append(P(t))
st += [P("8. Conclusion and appendix", H1), P(f"Combining time since maintenance, error history and sensor statistics catches all {RF['events']} test faults at about {RF['false_alarms_per_day']:.1f} false alarms per day, far above the usage-age baseline ({pc(BL['recall'])}). The scheduling simulation makes the staffing trade-off explicit. <b>Future work:</b> because the sensor shift starts about 48 hours before a fault, a 48-hour horizon would give longer lead time (the mentor sets the horizon); test on real workshop logs, predict which component will fail, add survival models, replace synthetic fields with real temperature and load and learn thresholds per machine."),
 P("<b>Appendix.</b> Source files: build_features.py, src/core.py, src/train.py, src/evidence.py, src/make_report.py, app/app.py, tests/test_acceptance.py, config.yaml. Reports: results.json, results_table.csv, feature_ledger.csv, error_analysis.md, experiment_log.md, test_log.txt, data_manifest.md. Dashboard screenshots: [add]. Repository: [add link]."),
 P("<b>AI-usage disclosure.</b> An AI assistant helped write the code and this report. The student has reproduced the pipeline and can explain every design choice. [Student to confirm before submission.]")]
def foot(c, d): c.setFont("Helvetica", 8); c.setFillColor(colors.grey); c.drawString(inch, .5 * inch, "ML-10 Workshop Machine Failure Forecaster"); c.drawRightString(A4[0] - inch, .5 * inch, f"Page {d.page}")
SimpleDocTemplate("reports/final_report.pdf", pagesize=A4, leftMargin=inch, rightMargin=inch, topMargin=.8 * inch, bottomMargin=.8 * inch, title="Workshop Machine Failure Forecaster (ML-10)").build(st, onFirstPage=foot, onLaterPages=foot)
json.dump(REC, open("reports/report_blocks.json", "w")); print("abstract words", nw)
