# Predict Credit Card Approvals

An interactive Python project for automatic credit approval using missing-value handling,
categorical encoding, feature scaling, imbalanced-class weighting, Logistic Regression,
and GridSearchCV.

## Setup

```bash
python -m pip install -r requirements.txt
python download_data.py
streamlit run app.py
```

The downloader retrieves the UCI Credit Approval dataset and stores it as `data/crx.csv`.

## Dashboard

- **Overview:** dataset size, approval rate, target balance, and a data preview.
- **Model lab:** trains a 5-fold GridSearchCV model, shows test metrics, ROC curve,
  confusion matrix, and the tested hyperparameters.
- **Applicant prediction:** enter applicant details and adjust the approval threshold.

The preprocessing pipeline imputes missing numeric values with the median and categorical
values with the most frequent category, scales numeric features, and one-hot encodes
categorical features. Grid search tunes Logistic Regression regularization and class
weighting (including `balanced` for the unbalanced target).