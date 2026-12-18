import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import RocCurveDisplay

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.model import TARGET, load_credit_data, train


st.set_page_config(page_title="Credit Approval Optimizer", layout="wide")
sns.set_theme(style="whitegrid")


@st.cache_data
def get_data():
    path = ROOT / "data" / "crx.csv"
    if not path.exists():
        return None
    return load_credit_data(str(path))


st.title("Automatic Credit Card Approval")
st.caption("Logistic Regression + GridSearchCV with preprocessing for missing and categorical data")

df = get_data()
if df is None:
    st.error("Dataset not found. Run `python download_data.py` from the project root.")
    st.stop()

tab_overview, tab_train, tab_predict = st.tabs(["Overview", "Model lab", "Applicant prediction"])

with tab_overview:
    col1, col2, col3 = st.columns(3)
    col1.metric("Records", f"{len(df):,}")
    col2.metric("Features", len(df.columns) - 1)
    approval_rate = df[TARGET].mean()
    col3.metric("Approval rate", f"{approval_rate:.1%}")
    st.subheader("Target balance")
    counts = df[TARGET].value_counts().rename(index={0: "Declined", 1: "Approved"})
    fig, ax = plt.subplots()
    sns.barplot(x=counts.index, y=counts.values, ax=ax)
    ax.set_ylabel("Applicants")
    st.pyplot(fig)
    st.subheader("Dataset preview")
    st.dataframe(df.head(20), use_container_width=True)

with tab_train:
    st.write("Grid search uses 5-fold stratified cross-validation and ROC AUC.")
    if st.button("Train and optimize model", type="primary"):
        with st.spinner("Searching hyperparameters..."):
            result = train(df)
        st.session_state["model_result"] = result

    result = st.session_state.get("model_result")
    if result is None:
        st.info("Choose “Train and optimize model” to start.")
    else:
        search = result["search"]
        metric_cols = st.columns(len(result["metrics"]))
        for col, (name, value) in zip(metric_cols, result["metrics"].items()):
            col.metric(name, f"{value:.3f}")

        st.subheader("Best configuration")
        st.json(search.best_params_)
        st.caption(f"Cross-validation ROC AUC: {search.best_score_:.3f}")

        left, right = st.columns(2)
        with left:
            fig, ax = plt.subplots()
            RocCurveDisplay.from_predictions(result["y_test"], result["probabilities"], ax=ax)
            ax.set_title("Test ROC curve")
            st.pyplot(fig)
        with right:
            fig, ax = plt.subplots()
            sns.heatmap(
                result["confusion_matrix"],
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=["Declined", "Approved"],
                yticklabels=["Declined", "Approved"],
                ax=ax,
            )
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            st.pyplot(fig)

        grid = pd.DataFrame(search.cv_results_)
        st.subheader("Grid-search results")
        columns = [
            c
            for c in (
                "param_classifier__C",
                "param_classifier__penalty",
                "param_classifier__alpha",
                "param_classifier__l1_ratio",
                "param_classifier__class_weight",
            )
            if c in grid.columns
        ] + ["mean_test_score", "std_test_score"]
        st.dataframe(grid[columns].sort_values("mean_test_score", ascending=False), use_container_width=True)

with tab_predict:
    st.write("Enter applicant details. The model must be trained in the Model lab tab first.")
    result = st.session_state.get("model_result")
    if result is None:
        st.info("Train the model before making a prediction.")
    else:
        X = df.drop(columns=TARGET)
        values = {}
        columns = st.columns(2)
        for index, column in enumerate(X.columns):
            with columns[index % 2]:
                if pd.api.types.is_numeric_dtype(X[column]):
                    minimum = float(X[column].min())
                    maximum = float(X[column].max())
                    default = float(X[column].median())
                    values[column] = st.number_input(
                        column,
                        min_value=minimum,
                        max_value=maximum,
                        value=min(max(default, minimum), maximum),
                    )
                else:
                    choices = sorted([str(v) for v in X[column].dropna().unique()])
                    values[column] = st.selectbox(column, choices)

        threshold = st.slider("Approval threshold", 0.05, 0.95, 0.50, 0.05)
        if st.button("Evaluate applicant", type="primary"):
            applicant = pd.DataFrame([values])
            probability = float(result["search"].predict_proba(applicant)[0, 1])
            approved = probability >= threshold
            st.metric("Approval probability", f"{probability:.1%}")
            if approved:
                st.success("Likely approved")
            else:
                st.warning("Likely declined")
