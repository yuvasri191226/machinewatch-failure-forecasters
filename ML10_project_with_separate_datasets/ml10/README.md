# Workshop Machine Failure Forecaster (Cybernaut ML-10)
Predicts a fault in the next 24 operating hours, compares alert policies and plans inspections under limited technician hours. **Recommends inspection only; no machine control; no guarantee of preventing failures.**

## Run
```
pip install -r requirements.txt
# put the 5 Kaggle PdM_*.csv files in data/raw/
python build_features.py        # -> data/processed/features.csv
python src/train.py             # -> models/model.joblib, reports/results.json, experiment_log.md
python -m pytest tests -v       # acceptance tests AT-01..03
python src/evidence.py          # -> reports/figures, feature_ledger, error_analysis, results_table
python src/make_report.py       # -> reports/final_report.pdf
python dashboard/build.py       # -> dashboard/index.html (open in browser, works offline)
streamlit run app/app.py        # interactive app: replay, CSV scoring, override, audit log
```
Team settings (horizon, technician hours, withheld machines) live in `config.yaml`.

## Requirement traceability
| Req | Where | Evidence |
|---|---|---|
| FR-01 horizon, resets, at-risk | build_features.py, config.yaml | will_fail, censoring_flag, rolling windows restart at maintenance |
| FR-02 compare 3 methods | src/train.py | baseline, Logistic Regression, Random Forest |
| FR-03 time-ordered + held-out machines | core.split, train.py | reports/results.json |
| FR-04 inspection scheduling | core.schedule | results.json "schedule" (16/8/4/2 h) |
| FR-05 alerts, lead time, confidence, factors | app/app.py, dashboard | calibrated risk, importance |
| NFR-01 no post-fault features | core.FEATS | test_NFR01 |
| NFR-02 no guarantees | UI text, README | Safety panel |
| NFR-03 override, audit, offline replay | app + dashboard | override button, audit log |
| AT-01/02/03 | tests/test_acceptance.py | reports/test_log.txt |

## Still to do yourself (SRS requires it)
- Replace config placeholders with your mentor's fault horizon, machines, withheld run and inspection budget, then rerun.
- Add the dataset licence to reports/data_manifest.md; write the final report (150-200 word abstract, 3 real references, 3 labelled EDA graphs, 3 error examples); record the 3-5 min demo.
- Disclose AI use. You must be able to explain every file in the viva (CP-5).

## Known limits
Synthetic Kaggle data; errors are a very strong precursor here, so scores are optimistic for real workshops. Only 3 failures fall on the held-out machines. temperature/load are random and unused by the models. operating_hours assumes machines always run.

## Login (dashboard)
Front-end demo only: technician@ml10.local or mentor@ml10.local, password ml10demo. It is NOT real security; use server-side auth for anything real.

## Deliverables checklist (SRS section 13)
SRS.pdf, reports/final_report.pdf, README.md, requirements.txt, environment.yml, source code, reports/data_manifest.md, reports/results_table.csv, reports/test_log.txt (acceptance evidence), reports/demo_script.md. Fault-label timeline, feature ledger, baseline/event metrics, cost-sensitive schedule, error analysis and dashboard are in reports/ and dashboard/.
Still yours to fill: student/team ID, mentor name, repo link, Kaggle licence text, dashboard screenshots, demo video, git history.
