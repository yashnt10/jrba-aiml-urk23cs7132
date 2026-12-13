# Model card: Malligai Fibernet churn model

## 1. What the model does

<!-- Write: what it predicts, who uses the result, which model you chose. -->

## 2. Data

<!-- Write: source file, rows after cleaning, train/test split, features used, columns left out and why. -->

## 3. Results

Test rows, class 1 = churn. Confusion is [[TN, FP], [FN, TP]].

| Model | Accuracy | Precision | Recall | F1 | Confusion |
|---|---|---|---|---|---|
| baseline | 0.733 | 0.000 | 0.000 | 0.000 | [[110, 0], [40, 0]] |
| logistic | 0.800 | 0.750 | 0.375 | 0.500 | [[105, 5], [25, 15]] |
| logistic_balanced | 0.680 | 0.429 | 0.600 | 0.500 | [[78, 32], [16, 24]] |
| tree | 0.747 | 0.571 | 0.200 | 0.296 | [[104, 6], [32, 8]] |
| leakage run (not for use) | 0.993 | 1.000 | 0.975 | 0.987 | [[110, 0], [1, 39]] |

<!-- Write: compare with the baseline, explain your choice with the cost figures, mention the cross-validation score and why the leakage run is not real. -->

## 4. Fairness check

`logistic_balanced` on the test rows, by area type:

| Area type | Customers | Actual churn % | Predicted churn % | Recall |
|---|---|---|---|---|
| Rural | 68 | 26.5 | 36.8 | 0.500 |
| Urban | 82 | 26.8 | 37.8 | 0.682 |

<!-- Write: the difference you see, what might cause it, and what MFN should do. -->

## 5. Limitations and safe use

<!-- Write: what limits the results, and what the model must NOT be used for. -->
