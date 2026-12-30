# Experiment log
- seed 42, horizon 24h, split {'train_end': '2015-08-31', 'val_start': '2015-09-01', 'val_end': '2015-10-30', 'test_start': '2015-11-01'}
- train rows (neg 12% subsample) 76710, models: baseline, LR(balanced), RF(120 trees, depth 10), HistGradientBoosting(200 iter)
- thresholds chosen on validation for <= 2.0 false alarms/day: {'Usage-age baseline': 0.8504875142591092, 'Logistic Regression': 0.5834414258434156, 'Random Forest': 0.18567993158706092, 'Gradient Boosting': 8.073501312027271e-05}
- runtime 40s
