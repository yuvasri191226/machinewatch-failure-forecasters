# Data / source manifest
- Source: Kaggle "Microsoft Azure Predictive Maintenance" (arnabbiswas1). Simulated data. **Check the licence on the Kaggle page and paste it here.**
- Files (unchanged, data/raw): PdM_telemetry, PdM_machines, PdM_errors, PdM_failures, PdM_maint.
- Synthetic columns: `load` ~ U(40,90); `temperature` = 35 + 0.4*load + N(0,2), seed 42. Random, unrelated to failures, EXCLUDED from models.
- Derived: operating_hours (hourly row count, assumes always running), hours_since_maint, 24h rolling stats (restart after maintenance), errors_24h, will_fail (failure in next 24h, current hour excluded), censoring_flag (last 24h of data, label unknown).
