# Model Selection Report

## 1. Objective

Evaluate three candidate models for customer churn prediction using F1-score, ROC-AUC, data-slice performance, p95 prediction latency, and serialized model size.

## 2. Experimental Setup

- Dataset: churn_v2.csv
- Train-test split: 80%-20%
- Random state: 42
- Classification threshold: 0.5
- Evaluation metrics: F1-score and ROC-AUC
- Data hash: 2b915d9a9afcfb66d9e13c119e4a7bc7b47dc0041af5c72dde6126e42a28570a

## 3. Candidate Comparison

| Model | F1 Score | ROC-AUC | P95 Latency (ms) | Model Size (bytes) |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.586826 | 0.791830 | 2.48571 | 3617 |
| Decision Tree | 0.526829 | 0.648885 | 2.47144 | 53147 |
| Random Forest | 0.500000 | 0.694640 | 30.62090 | 8556418 |

## 4. Data Slice Analysis

### Logistic Regression

| Data Slice | F1 Score | Samples |
|---|---:|---:|
| Contract: month-to-month | 0.643 | 191 |
| Contract: two-year | 0.182 | 49 |
| Contract: one-year | 0.375 | 60 |
| Internet: none | 0.111 | 66 |
| Internet: fiber | 0.653 | 138 |
| Internet: dsl | 0.625 | 96 |

The results show weaker performance for the two-year contract and customers without internet service. These groups require further investigation.

## 5. Selection Rationale

Logistic Regression is selected as the current candidate champion because it achieved the highest overall F1-score (0.587) and ROC-AUC (0.792).

It also has a low p95 prediction latency of approximately 2.49 ms and the smallest serialized model size (3,617 bytes).

Decision Tree achieved a similar latency but lower predictive performance and a larger model size.

Random Forest achieved lower F1 and ROC-AUC, with substantially higher latency and model size.

## 6. Limitations

The data-slice results indicate uneven performance across customer groups. In particular, the two-year contract and no-internet groups have low F1-scores.

The latency measurements are local measurements and may differ in the deployment environment.

The current selection is provisional until the promotion gate and deployment latency budget are validated.

## 7. Conclusion

Logistic Regression is the preferred candidate for the next stage of the AI381 Lab 3 pipeline. Final promotion remains subject to the automated quality gate and latency budget.
