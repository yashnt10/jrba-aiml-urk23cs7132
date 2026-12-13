# Model card: Malligai Fibernet churn model

## 1. What the model does

MFN is a fibre broadband company that uses this model to predict customer churn for the upcoming month. The model's predictions are acted upon by the customer retention team, who contact at-risk customers. The chosen model for this task is the balanced logistic regression, which provides a balanced approach to handling class imbalances.

## 2. Data

The dataset includes 621 raw rows, with 600 clean rows. The 21 removed rows had no churn outcome (5), a repeated customer ID (12) or an invalid tenure (4). Missing speeds are kept and filled with the training median inside the pipeline. It is split into 450 training and 150 testing rows. Features such as `plan` and `payment_mode` are included, while `final_bill_raised` is excluded to prevent data leakage, as it directly indicates whether a customer has churned. Customer ID is left out because it is only an identifier, and area and area type because MFN's offers must not depend on where a customer lives.

## 3. Results

Test rows, class 1 = churn. Confusion is [[TN, FP], [FN, TP]].

| Model | Accuracy | Precision | Recall | F1 | Confusion |
|---|---|---|---|---|---|
| baseline | 0.733 | 0.000 | 0.000 | 0.000 | [[110, 0], [40, 0]] |
| logistic | 0.800 | 0.750 | 0.375 | 0.500 | [[105, 5], [25, 15]] |
| logistic_balanced | 0.680 | 0.429 | 0.600 | 0.500 | [[78, 32], [16, 24]] |
| tree | 0.747 | 0.571 | 0.200 | 0.296 | [[104, 6], [32, 8]] |
| leakage run (not for use) | 0.993 | 1.000 | 0.975 | 0.987 | [[110, 0], [1, 39]] |

The chosen model, logistic_balanced, has an F1 score of 0.500, with 5-fold cross-validation results of 0.527 ± 0.055. Compared with plain logistic regression, it finds 24 of the 40 leavers instead of 15. It needs 56 calls instead of 20, about ₹1,800 more, while one lost customer costs about ₹8,388 a year. Keeping even one of the 9 extra leavers would cover the extra calls. The baseline finds none. The leakage run's performance is not realistic, as it includes a direct indicator of churn.

## 4. Fairness check

`logistic_balanced` on the test rows, by area type:

| Area type | Customers | Actual churn % | Predicted churn % | Recall |
|---|---|---|---|---|
| Rural | 68 | 26.5 | 36.8 | 0.500 |
| Urban | 82 | 26.8 | 37.8 | 0.682 |

The model exhibits a disparity in recall between rural (0.500) and urban (0.682) customer groups, despite similar actual churn rates (26.5% and 26.8%). One possible cause is that rural leavers had fewer support calls (1.45 against 2.20), so a model that treats calls as a warning sign may miss them. They also had more outages (2.29 against 1.16). MFN should contact rural customers after repeated outages even if they have not called, and check rural recall again as new data arrives.

## 5. Limitations and safe use

The model must not be used to determine customer eligibility for services or offers based on location. The small test set (150 rows, 68 rural) and the presence of false alarms (32) should be considered. The model should be used as a guide for retention efforts, not as the sole factor in decision-making.
