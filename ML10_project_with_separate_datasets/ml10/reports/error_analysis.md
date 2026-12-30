# Error analysis

## 1. False alarm (random forest) (machine 77, 2015-11-23 11:00:00)
- Score 0.862; features {'errors_24h': 1.0, 'hours_since_maint': 389.0, 'vibration_mean_24h': 39.3, 'volt_mean_24h': 190.9}
- No fault within 24h; no later fault in data
- Why: 1 errors in 24h looked like a pre-fault burst, but error bursts do not always end in a fault. This costs one unnecessary inspection.

## 2. False alarm (random forest) (machine 89, 2015-11-01 22:00:00)
- Score 0.759; features {'errors_24h': 2.0, 'hours_since_maint': 1024.0, 'vibration_mean_24h': 42.0, 'volt_mean_24h': 171.9}
- No fault within 24h; next fault only 16.5 days later
- Why: 2 errors in 24h looked like a pre-fault burst, but error bursts do not always end in a fault. This costs one unnecessary inspection.

## 3. Missed fault (usage-age baseline) (machine 39, 2015-12-27 06:00:00)
- Score 0.997; features {'errors_24h': 2.0, 'hours_since_maint': 348.0, 'vibration_mean_24h': 38.9, 'volt_mean_24h': 166.4}
- Fault at 2015-12-27 06:00:00. Baseline never alerted; random forest alerted (2 errors in 24h).
- Why: Baseline only sees time since service and machine age, so a recently serviced machine looks safe even when errors pile up.

## By machine model (random forest, test)
{"model1": {"events": 29, "caught": 29, "recall": 1.0, "median_lead_h": 24.0, "episodes": 39, "precision": 0.744, "false_alarms_per_day": 0.164}, "model2": {"events": 26, "caught": 26, "recall": 1.0, "median_lead_h": 24.0, "episodes": 40, "precision": 0.65, "false_alarms_per_day": 0.23}, "model3": {"events": 28, "caught": 28, "recall": 1.0, "median_lead_h": 24.0, "episodes": 62, "precision": 0.452, "false_alarms_per_day": 0.557}, "model4": {"events": 28, "caught": 28, "recall": 1.0, "median_lead_h": 24.0, "episodes": 70, "precision": 0.4, "false_alarms_per_day": 0.689}}

## Ablation: no error features
{"events": 111, "caught": 111, "recall": 1.0, "median_lead_h": 24.0, "episodes": 181, "precision": 0.613, "false_alarms_per_day": 1.148}
