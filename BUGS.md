# Bugs fixed in ml_utils.py

| # | Function | What goes wrong | Cause in the code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | `apply_threshold` | A probability equal to the threshold gives 0 | used `>` | changed to `>=` | The starter test expected `[1]` and got `[0]`; Claude (AI) pointed me to the line and I saw `>` should be `>=` |
| 2 | `encode_labels` | `"Yes"` raises `KeyError` | looked up the raw value | `v.strip().lower()` before the lookup | Claude (AI) found it; its test failed with `KeyError: 'Yes'`. I worked out why: dictionary keys are case-sensitive, so "Yes" does not match "yes"; the value needs `strip()` and `lower()` before the lookup |
| 3 | `split_and_scale` | Test rows influence the scaling (leakage), with no error | scaler fitted on all of `X` before the split | split first, then fit on `X_train` | Claude (AI) found it; its test showed the training mean was not 0. I worked out why: the scaler learned from all rows, so information from the test rows leaked into training |
| 4 | `confusion_counts` | False positives and false negatives are swapped | `fp` and `fn` increased in the wrong branches | swapped the two lines | Claude (AI) found it; its test got `(3, 2, 1, 2)` instead of `(3, 1, 2, 2)`. I worked out why: a customer who left but was predicted to stay is a false negative, not a false positive, and that mistake costs MFN about ₹8,388 |
| 5 | `precision_recall` | Crashes when nothing is predicted as churn | no check for a zero denominator | return 0.0 when the denominator is 0 | Claude (AI) found it; its test raised `ZeroDivisionError`. I worked out why: when nothing is predicted as churn, TP and FP are both 0, so precision divides by zero |
| 6 | `f1` | Gives 0.75 instead of 0.667 | used the arithmetic mean | `2 * P * R / (P + R)` | Claude (AI) found it; its test got 0.75. I worked out why it matters: with precision 1.0 and recall 0, the plain average gives 0.5 but F1 gives 0, and a model that finds no leavers should score zero |
