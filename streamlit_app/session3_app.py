import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_curve, auc
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

sns.set(style="whitegrid")

# ------------------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------------------
st.set_page_config(
    page_title="Capstone Session 3 — Modeling",
    layout="wide"
)

st.title("🤖 Session 3 — Predictive Modeling")

# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------
DATA_PATH = "C:/github/Capstone_Aura/data_raw/NSMES1988.csv"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()

# ------------------------------------------------------------
# BUILD BINARY TARGET FROM EMERGENCY COUNTS
# ------------------------------------------------------------
def build_binary_target(df, col="emergency"):
    if col not in df.columns:
        st.error("❌ Column 'emergency' not found in dataset.")
        st.stop()

    # If already binary, use as-is
    if df[col].nunique() == 2:
        return df[col].astype(int)

    # If numeric with multiple values, convert to binary
    if df[col].dtype in ["int64", "float64"]:
        return (df[col] > 0).astype(int)

    # If categorical, fallback to dummy encoding
    df_dummies = pd.get_dummies(df[col], drop_first=True)
    if df_dummies.shape[1] == 1:
        return df_dummies.iloc[:, 0]

    st.error("❌ Could not determine binary target from 'emergency'.")
    st.stop()

# Create binary target
y = build_binary_target(df, "emergency")
st.sidebar.success("Binary target created: emergency > 0 → 1")

# ------------------------------------------------------------
# FEATURE ENCODING
# ------------------------------------------------------------
# Drop original emergency column (we already converted it)
df_features = df.drop(columns=["emergency"])

# Encode categorical variables
df_encoded = pd.get_dummies(df_features, drop_first=True)

# Define X
X = df_encoded

# ------------------------------------------------------------
# TRAIN/TEST SPLIT
# ------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# ------------------------------------------------------------
# SIDEBAR — MODEL SELECTION
# ------------------------------------------------------------
st.sidebar.header("Model Selection")

model_choice = st.sidebar.selectbox(
    "Choose a model:",
    ["Logistic Regression", "Decision Tree", "Random Forest"]
)

if model_choice == "Logistic Regression":
    model = LogisticRegression(max_iter=300)
elif model_choice == "Decision Tree":
    model = DecisionTreeClassifier(max_depth=5)
else:
    model = RandomForestClassifier(n_estimators=200)

# ------------------------------------------------------------
# TRAIN MODEL
# ------------------------------------------------------------
model.fit(X_train, y_train)
preds = model.predict(X_test)

# ------------------------------------------------------------
# METRICS
# ------------------------------------------------------------
st.subheader("Model Performance")

metrics = {
    "Accuracy": accuracy_score(y_test, preds),
    "Precision": precision_score(y_test, preds),
    "Recall": recall_score(y_test, preds),
    "F1 Score": f1_score(y_test, preds)
}

st.write(pd.DataFrame(metrics, index=[model_choice]))

# ------------------------------------------------------------
# CONFUSION MATRIX
# ------------------------------------------------------------
st.subheader("Confusion Matrix")

cm = confusion_matrix(y_test, preds)
fig, ax = plt.subplots(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
st.pyplot(fig)

# ------------------------------------------------------------
# ROC CURVE
# ------------------------------------------------------------
st.subheader("ROC Curve")

probs = model.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, probs)
roc_auc = auc(fpr, tpr)

fig, ax = plt.subplots(figsize=(6,4))
ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
ax.plot([0,1], [0,1], "k--")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve")
ax.legend()
st.pyplot(fig)

# ------------------------------------------------------------
# FEATURE IMPORTANCE (TREE MODELS)
# ------------------------------------------------------------
if model_choice in ["Decision Tree", "Random Forest"]:
    st.subheader("Feature Importance")

    importances = pd.Series(model.feature_importances_, index=X.columns)
    st.write(importances.sort_values(ascending=False).head(20))
