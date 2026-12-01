# Bank telemarketing ranking under a fixed call budget

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1p9W6ca6ohdS1LxjvalY74XhQR71x4hFz?usp=sharing)

A bank can only afford to call **20% of its eligible customers**. This project ranks 41,188 real customers so that those calls reach as many future subscribers as possible. It uses only information that exists *before* a call is made, and it is evaluated on a later time period the model never saw.

Individual project for *Advanced Data Analytics Algorithms, Machine Learning* at UTS (2026).

## Results

The models were tested on the most recent 20% of the data (8,238 customers), kept untouched until the end.

| Model | Subscribers captured in top 20% | Lift vs random | Average precision |
|---|---|---|---|
| Random targeting | 20.0% | 1.00× | 0.308 |
| **Logistic regression** | **27.1%** | **1.36×** | 0.339 |
| Gradient boosting (HGB) | 26.5% | 1.33× | 0.375 |
| HGB, class-weighted | 25.0% | 1.25× | 0.365 |
| HGB + call `duration` *(invalid, leaks the outcome)* | 37.3% | 1.87× | 0.530 |

![Model comparison at the 20% budget](figures/02_model_comparison.png)

**What the results show**

- **The metric matches the decision.** The business picks a fixed share of customers to call, so the main metric is *Capture@20%*: the share of all subscribers who land in the called group. Accuracy is not used, because only 4.8% of training customers subscribed.
- **The comparison was set before testing.** Gradient boosting was declared the challenger before the test block was opened. On a paired moving-block bootstrap, its difference from logistic regression was −0.7 pp (95% CI −4.9 to +3.2), so it did **not** show a real improvement.
- **Leakage check.** `duration` (call length) is only known after a call has started. Including it would have produced a false +10.8 pp gain, so it is excluded from every valid model.

![Leakage audit](figures/05_leakage_audit.png)

- **The best model depends on the budget.** Logistic regression wins or ties at budgets up to 20% of customers, and boosting wins from 25% upwards. A different staffing level needs its own evaluation.

![Budget sensitivity](figures/11_budget_sensitivity.png)

- **Pooled AUC can mislead when data drifts.** The subscription rate rises from 4.8% in training to 30.8% in the test period. Pooled ROC AUC ranks boosting first (0.58 vs 0.46), but within each time slice logistic regression ranks customers better (0.61 vs 0.51). An exact pair decomposition of AUC explains the gap.

![AUC decomposition](figures/09_auc_decomposition.png)

## Method

1. **Data integrity.** The notebook downloads the official [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) file and checks its SHA-256 hash before reading any rows.
2. **Chronological split.** The data is split 60/20/20 into train, validation and test, in time order with no shuffling.
3. **Model selection.** Candidates are chosen by expanding-window cross-validation inside the training period only. Encoders and scalers are refitted within every fold.
4. **Calibration.** An order-preserving Platt calibration is fitted on the validation block. Ranking always uses the raw scores, so calibration cannot change who gets called.
5. **Evaluation.** Fixed-budget metrics (Capture@K, precision@K, lift), a tie audit at the cutoff, and paired block-bootstrap confidence intervals.
6. **Diagnostics.** These were added after the main test and are labelled as exploratory:
   - temporal slices
   - budget sweep
   - `pdays` sentinel recoding
   - rolling refits
   - age-group monitoring
   - a pairwise ranking objective written from scratch in NumPy, with Adam and a gradient check

## Run it

The quickest way is the **Open in Colab** badge above. To run it locally instead:

```bash
pip install -r requirements.txt
jupyter notebook bank_marketing_ranking.ipynb
```

The notebook downloads the data, pins its library versions and fixes its random seed. It regenerates every table, plus the figures in `figures/`.

## Files

```
bank_marketing_ranking.ipynb   full pipeline, analysis and figures
figures/                       the 14 figures the notebook produces
requirements.txt               pinned dependencies
```

## Data

Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems*, 62, 22–31.

The data contains only customers who were actually contacted. This is therefore a response-ranking model, not an uplift or causal model.
