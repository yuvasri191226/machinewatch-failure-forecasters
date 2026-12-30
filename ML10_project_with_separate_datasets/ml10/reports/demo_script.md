# 3-5 minute demo script (ML-10)
1. (0:00) Problem: rare faults, limited technician hours. Show the SRS question.
2. (0:30) Data: Kaggle Azure PdM, 5 files, raw untouched. Show Fig 1 (imbalance) and the label timeline (Fig 4).
3. (1:15) Leakage care: open the feature ledger. Explain the 24h label, maintenance reset and censoring.
4. (1:45) Results: Models view. Baseline 42% vs learned models 100% recall; explain false alarms/day, not accuracy.
5. (2:30) Dashboard: Alerts view, override one alert, show the audit log; replay another day (offline replay).
6. (3:15) Schedule view: drop technician hours 16 -> 2, point out missed faults and cost (AT-03). Change the costs.
7. (3:45) Safety view: type an unknown machine ID (AT-02). State limits: simulated data, no guarantee, human decides.
8. (4:30) Run pytest live: 5 tests pass. Be ready for the viva change: new horizon in config.yaml, rerun train.py, plus a new machine trace.
