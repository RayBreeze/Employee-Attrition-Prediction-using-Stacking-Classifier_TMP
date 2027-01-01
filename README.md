# Employee Attrition Prediction using Stacking Classifier

by Samman Das, 5th Sem, Computer Science & Engineering Department

Identifying employees who are likely to resign with a two-level model: Random Forest, Gradient Boosting and XGBoost make predictions, and a logistic regression learns how to combine them.

```
Level 0:  Random Forest    Gradient Boosting    XGBoost
                 \               |               /
          out-of-fold probabilities + original features
                                 |
Level 1:               Logistic Regression  ->  risk of leaving
```

## Results (294 unseen employees, 47 leavers)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Avg. precision |
|---|---|---|---|---|---|---|
| Random Forest | 0.796 | 0.411 | 0.638 | 0.500 | 0.778 | 0.423 |
| Gradient Boosting | 0.850 | 0.552 | 0.340 | 0.421 | 0.797 | 0.480 |
| XGBoost | 0.830 | 0.469 | 0.489 | 0.479 | 0.787 | 0.516 |
| Simple average | 0.850 | 0.541 | 0.426 | 0.476 | 0.797 | 0.486 |
| Logistic Regression | 0.867 | 0.605 | 0.489 | 0.541 | 0.818 | 0.591 |
| **Stacking** | **0.874** | **0.679** | **0.404** | **0.507** | **0.819** | **0.591** |

Each model uses its own threshold, chosen on out-of-fold training predictions.

- Stacking ranks employees better than each of its base models
- Plain logistic regression does just as well, so the simpler model would be preferable in practice
- **Main risk factors:** overtime, low income, many previous employers, frequent travel
- With only 47 leavers in the test set, small differences are not meaningful


## Workflow

1. **EDA** – attrition by demographics, role, pay, tenure and satisfaction
2. **Train/test split** – 80/20, stratified
3. **Feature engineering** – pay relative to job level, promotion wait, job hopping, average satisfaction
4. **Training** – three base models against dummy and logistic baselines
5. **Tuning** – randomised search per base model, then regularisation and inputs of the meta-model
6. **Stacking** – meta-model trained on out-of-fold predictions
7. **Evaluation** – classification metrics, ROC-AUC with confidence interval, risk drivers

## Run it

```bash
pip install -r requirements.txt
jupyter notebook notebooks/attrition_stacking_classifier.ipynb
```

**Tech stack:** Python, pandas, NumPy, Matplotlib, seaborn, scikit-learn, XGBoost
