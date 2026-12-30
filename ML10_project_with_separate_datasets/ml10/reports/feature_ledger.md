# Feature availability ledger

| Feature                                 | Source              | Window / when known                             | Known at prediction time?   | Used in model?                                |
|:----------------------------------------|:--------------------|:------------------------------------------------|:----------------------------|:----------------------------------------------|
| volt, rotate, pressure, vibration       | PdM_telemetry       | Reading at hour t                               | Yes                         | Yes                                           |
| *_mean_24h, *_std_24h                   | PdM_telemetry       | Window t-23h..t, restarts after maintenance     | Yes                         | Yes                                           |
| *_change (3h mean minus 24h mean)       | PdM_telemetry       | Windows ending at t                             | Yes                         | Yes                                           |
| errors_24h, error1..5_24h               | PdM_errors          | Errors in t-23h..t                              | Yes                         | Yes (strong precursor in this simulated data) |
| hours_since_maint, hours_since_comp1..4 | PdM_maint           | Last maintenance at or before t                 | Yes                         | Yes                                           |
| age, model_code                         | PdM_machines        | Static machine info                             | Yes                         | Yes                                           |
| operating_hours                         | PdM_telemetry       | Row count up to t (assumes machine always runs) | Yes                         | Yes                                           |
| load, temperature                       | Synthetic (seed 42) | Random numbers                                  | n/a                         | No (random, no signal)                        |
| will_fail                               | PdM_failures        | Failure in (t, t+24h]                           | NO: future                  | No (target only)                              |
| fault_date / failure time               | PdM_failures        | After the fault                                 | NO: post-fault              | No (NFR-01)                                   |
| censoring_flag                          | Derived             | Last 24h of data, label unknown                 | NO: uses data end           | No (rows dropped from scoring)                |