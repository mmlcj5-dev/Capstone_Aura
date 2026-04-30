import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

import shap
shap.initjs()

sns.set(style="whitegrid")

# ------------------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------------------
st.set_page_config(
    page_title="Capstone Session 4 — Tuning & Explainability",
    layout="wide"
)

st.title("🔧 Session 4 — Model Tuning & Explainability")

# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------
DATA_PATH = "C:/github/Capstone_Aura/data_raw/NSMES1988.csv"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()

# Binary target
y = (df["emergency"] > 0).astype(int)
X = pd.get_dummies(df.drop(columns=["emergency"]), drop_first=True)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# ------------------------------------------------------------
# SIDEBAR — MODEL SELECTION
# ------------------------------------------------------------
st.sidebar.header("Model Tuning")

model_choice = st.sidebar.selectbox(
    "Choose a model to tune:",
    ["Logistic Regression", "Decision Tree", "Random Forest"]
)

# ------------------------------------------------------------
# PARAM GRIDS
# ------------------------------------------------------------
param_grids = {
    "Logistic Regression": {
        "C": [0.1, 1, 10],
        "penalty": ["l2"],
        "solver": ["lbfgs"]
    },
    "Decision Tree": {
        "max_depth": [3, 5, 10, None],
        "min_samples_split": [2, 5, 10]
    },
    "Random Forest": {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 5, 10, 20],
        "min_samples_split": [2, 5, 10]
    }
}

models = {
    "Logistic Regression": LogisticRegression(max_iter=300),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier()
}

# ------------------------------------------------------------
# RUN TUNING
# ------------------------------------------------------------
if st.sidebar.button("Run Tuning"):
    st.subheader("🔍 Running Hyperparameter Tuning...")

    model = models[model_choice]
    grid = GridSearchCV(
        model,
        param_grids[model_choice],
        cv=5,
        scoring="f1",
        n_jobs=-1
    )
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_

    st.success(f"Best Parameters: {grid.best_params_}")

    preds = best_model.predict(X_test)
    probs = best_model.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy": accuracy_score(y_test, preds),
        "Precision": precision_score(y_test, preds),
        "Recall": recall_score(y_test, preds),
        "F1 Score": f1_score(y_test, preds),
        "AUC": roc_auc_score(y_test, probs)
    }

    st.subheader("📊 Tuned Model Performance")
    st.write(pd.DataFrame(metrics, index=[model_choice]))

    # Confusion matrix
    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_test, preds)
    fig, ax = plt.subplots(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    st.pyplot(fig)

    # SHAP explainability
    st.subheader("🔎 SHAP Feature Importance")
    explainer = shap.TreeExplainer(best_model)
    shap_values = explainer.shap_values(X_test)

    fig = shap.summary_plot(shap_values[1], X_test, show=False)
    st.pyplot(bbox_inches="tight")