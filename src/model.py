from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET = "approved"


def load_credit_data(path: str = "data/crx.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    df[TARGET] = df[TARGET].map({"+": 1, "-": 0})
    df = df.dropna(subset=[TARGET])
    df = df.replace("?", np.nan)
    df[TARGET] = df[TARGET].astype(int)
    return df


def make_pipeline(df: pd.DataFrame) -> tuple[ColumnTransformer, GridSearchCV]:
    feature_columns = [c for c in df.columns if c != TARGET]
    numeric_columns = df[feature_columns].select_dtypes(include="number").columns.tolist()
    categorical_columns = [c for c in feature_columns if c not in numeric_columns]

    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ]
    )
    model = Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(max_iter=3000, solver="liblinear", random_state=42),
            ),
        ]
    )
    classifier_params = LogisticRegression().get_params()
    if "penalty" in classifier_params:
        param_grid = {
            "classifier__C": [0.01, 0.1, 1.0, 10.0],
            "classifier__penalty": ["l1", "l2"],
            "classifier__class_weight": [None, "balanced"],
        }
    else:
        param_grid = {
            "classifier__alpha": [100.0, 10.0, 1.0, 0.1],
            "classifier__l1_ratio": [0.0, 1.0],
            "classifier__class_weight": [None, "balanced"],
        }
    search = GridSearchCV(
        model,
        param_grid,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="roc_auc",
        n_jobs=-1,
        refit=True,
        return_train_score=True,
    )
    return preprocessor, search


def train(df: pd.DataFrame, test_size: float = 0.2):
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    _, search = make_pipeline(df)
    search.fit(X_train, y_train)
    probabilities = search.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Balanced accuracy": balanced_accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1": f1_score(y_test, predictions, zero_division=0),
        "ROC AUC": roc_auc_score(y_test, probabilities),
    }
    return {
        "search": search,
        "X_test": X_test,
        "y_test": y_test,
        "probabilities": probabilities,
        "predictions": predictions,
        "metrics": metrics,
        "confusion_matrix": confusion_matrix(y_test, predictions),
    }
