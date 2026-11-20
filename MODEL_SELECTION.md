
# Model Selection Report

## 1. Objective

Evaluate three candidate models for customer churn prediction using F1-score, ROC-AUC, data-slice performance, p95 prediction latency, and serialized model size.

The goal is to select the best-performing model while considering prediction speed, model size, and performance across different customer groups.

## 2. Experimental Setup

- Dataset: `churn_v2.csv`
- Train-test split: 80%-20%
- Random state: 42
- Classification threshold: 0.5
- Evaluation metrics: F1-score and ROC-AUC
- Additional measurements: P95 latency and serialized model size
- Latency budget: 50 ms
- Data SHA256:

`2b915d9a9afcfb66d9e13c119e4a7bc7b47dc0041af5c72dde6126e42a28570a`

## 3. Candidate Comparison

The following results were obtained from the latest training pipeline execution.

| Model | F1 Score | ROC-AUC | P95 Latency (ms) | Model Size (bytes) |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.586826 | 0.791830 | 2.377025 | 3,617 |
| Decision Tree | 0.526829 | 0.648885 | 2.448230 | 53,147 |
| Random Forest | 0.500000 | 0.694640 | 31.344080 | 8,556,418 |

### MLflow Run IDs

| Model | MLflow Run ID |
|---|---|
| Logistic Regression | `4ad609610d664787aa2696a19bd5b931` |
| Decision Tree | `86510c36d3dd4315b9703202eada72e5` |
| Random Forest | `77429d1aea9847b8a1a0dd16cdbc3798` |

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

The results show weaker performance for customers with two-year contracts and customers without internet service.

These groups require further investigation and may benefit from additional data analysis and model improvements.

## 5. Selection Rationale

Logistic Regression is selected as the best candidate among the three evaluated models.

It achieved:

- The highest F1-score: 0.586826.
- The highest ROC-AUC: 0.791830.
- The lowest P95 latency: 2.377025 ms.
- The smallest serialized model size: 3,617 bytes.

Decision Tree achieved lower predictive performance and a larger model size.

Random Forest achieved lower F1 and ROC-AUC scores, with substantially higher prediction latency and model size.

Therefore, Logistic Regression provides the best balance between predictive performance, inference speed, and model size in this experiment.

## 6. Automated Promotion Gate

The training pipeline selects the candidate with the highest F1-score and compares it against the currently registered champion model.

The promotion gate applies two conditions:

1. The candidate F1-score must be strictly greater than the champion F1-score.
2. The candidate P95 latency must not exceed the 50 ms latency budget.

### Latest Promotion Test

| Metric | Current Champion | Candidate |
|---|---:|---:|
| F1 Score | 0.586826 | 0.586826 |
| P95 Latency | — | 2.377 ms |

The candidate was blocked because its F1-score was equal to the current champion's score.

Pipeline output:

`PROMOTION BLOCKED: Candidate F1 is not better.`

`Pipeline stopped: existing champion retained.`

This confirms that the automated promotion gate prevents promotion when a candidate does not improve predictive performance.

The existing champion remains unchanged.

## 7. Limitations

- Data-slice results indicate uneven performance across customer groups.
- Customers with two-year contracts and customers without internet service have relatively low F1-scores.
- Latency measurements were collected locally and may differ in other deployment environments.
- The current dataset may not represent all possible customer behavior.
- The promotion gate requires strict improvement in F1-score, even when a candidate has equivalent performance.

Further improvements should focus on data quality, feature engineering, and performance across underrepresented customer groups.

## 8. Conclusion

Logistic Regression is the best-performing candidate among the three evaluated models.

It achieved the highest F1-score and ROC-AUC while maintaining the lowest inference latency and smallest model size.

However, the latest candidate was not promoted because its F1-score did not exceed the existing champion's score.

The automated promotion gate correctly blocked the candidate and retained the existing champion.

This demonstrates the use of MLflow experiment tracking, model comparison, and automated quality control in the AI381 Lab 3 pipeline.