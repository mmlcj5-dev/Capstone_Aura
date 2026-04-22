import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from io import StringIO

# ------------------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------------------
st.set_page_config(
    page_title="Capstone Session 2 — Exploratory Data Analysis",
    layout="wide"
)

st.title("📊 Session 2 — Exploratory Data Analysis (EDA)")

# ------------------------------------------------------------
# SIDEBAR NAVIGATION
# ------------------------------------------------------------
st.sidebar.header("Navigation")
page = st.sidebar.radio(
    "Go to:",
    [
        "Overview",
        "Numeric Distributions",
        "Categorical Distributions",
        "Correlation Heatmap",
        "Missing Values",
        "Outlier Detection",
        "Pairplot (Optional)"
    ]
)

# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------
DATA_PATH = "C:/github/Capstone_Aura/data_raw/NSMES1988.csv"  # adjust if needed

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()

numeric_cols = df.select_dtypes(include=[np.number]).columns
categorical_cols = df.select_dtypes(include=["object", "category"]).columns

# ------------------------------------------------------------
# PAGE: OVERVIEW
# ------------------------------------------------------------
if page == "Overview":
    st.subheader("Dataset Overview")
    st.dataframe(df.head())

    st.subheader("Dataset Info")
    buffer = StringIO()
    df.info(buf=buffer)
    st.text(buffer.getvalue())

    st.write(f"**Rows:** {df.shape[0]}")
    st.write(f"**Columns:** {df.shape[1]}")

    st.subheader("Summary Statistics")
    st.write(df.describe(include="all"))

# ------------------------------------------------------------
# PAGE: NUMERIC DISTRIBUTIONS
# ------------------------------------------------------------
elif page == "Numeric Distributions":
    st.subheader("Numeric Feature Distributions")

    for col in numeric_cols:
        st.markdown(f"### {col}")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(df[col], kde=True, bins=30, ax=ax)
        ax.set_title(f"Distribution of {col}")
        st.pyplot(fig)

# ------------------------------------------------------------
# PAGE: CATEGORICAL DISTRIBUTIONS
# ------------------------------------------------------------
elif page == "Categorical Distributions":
    st.subheader("Categorical Feature Distributions")

    for col in categorical_cols:
        st.markdown(f"### {col}")
        fig, ax = plt.subplots(figsize=(6, 4))
        df[col].value_counts().plot(kind="bar", ax=ax)
        ax.set_ylabel("Count")
        ax.set_title(f"Counts for {col}")
        st.pyplot(fig)

# ------------------------------------------------------------
# PAGE: CORRELATION HEATMAP
# ------------------------------------------------------------
elif page == "Correlation Heatmap":
    st.subheader("Correlation Heatmap")

    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    ax.set_title("Correlation Heatmap")
    st.pyplot(fig)

# ------------------------------------------------------------
# PAGE: MISSING VALUES
# ------------------------------------------------------------
elif page == "Missing Values":
    st.subheader("Missing Values Summary")

    st.write(df.isnull().sum())

    st.subheader("Missing Values Heatmap")
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.heatmap(df.isnull(), cbar=False, ax=ax)
    ax.set_title("Missing Values Heatmap")
    st.pyplot(fig)

# ------------------------------------------------------------
# PAGE: OUTLIER DETECTION
# ------------------------------------------------------------
elif page == "Outlier Detection":
    st.subheader("Outlier Detection (IQR Method)")

    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        outliers = df[(df[col] < Q1 - 1.5 * IQR) | (df[col] > Q3 + 1.5 * IQR)]

        st.write(f"**{col}:** {len(outliers)} outliers")

        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(x=df[col], ax=ax)
        ax.set_title(f"Boxplot for {col}")
        st.pyplot(fig)

# ------------------------------------------------------------
# PAGE: PAIRPLOT
# ------------------------------------------------------------
elif page == "Pairplot (Optional)":
    st.subheader("Pairplot (May Take Time)")

    run_plot = st.checkbox("Generate Pairplot")

    if run_plot:
        fig = sns.pairplot(df[numeric_cols])
        st.pyplot(fig)
