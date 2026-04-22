from io import StringIO
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------------------
st.set_page_config(
    page_title="Capstone Session 1 — Data Inspection",
    layout="wide"
)

st.title("📊 Capstone Session 1 — Data Import, Cleaning & Visualization")

# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------
st.sidebar.header("Navigation")
page = st.sidebar.radio(
    "Go to:",
    ["Dataset Preview", "Summary Statistics", "Visualizations", "Memory Usage", "Export Cleaned Data"]
)

# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------
DATA_PATH = "C:/github/Capstone_Aura/data_raw/NSMES1988.csv"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()

# ------------------------------------------------------------
# PAGE 1 — DATASET PREVIEW
# ------------------------------------------------------------
if page == "Dataset Preview":
    st.subheader("Dataset Preview")
    st.write("Here are the first few rows of the dataset:")
    st.dataframe(df.head())

    st.subheader("Dataset Info")
    buffer = StringIO()
    df.info(buf=buffer)
    info_str = buffer.getvalue()
    st.text(info_str)

    st.write(f"**Shape:** {df.shape[0]} rows × {df.shape[1]} columns")

# ------------------------------------------------------------
# PAGE 2 — SUMMARY STATISTICS
# ------------------------------------------------------------
elif page == "Summary Statistics":
    st.subheader("Summary Statistics")
    st.write(df.describe(include="all"))

    st.subheader("Age Column Stats")
    st.write(df["age"].describe())

    st.subheader("Income Column Stats")
    st.write(df["income"].describe())

# ------------------------------------------------------------
# PAGE 3 — VISUALIZATIONS
# ------------------------------------------------------------
elif page == "Visualizations":
    st.subheader("📈 Visualizations")

    # Histogram: Age
    st.markdown("### Age Distribution")
    fig, ax = plt.subplots()
    ax.hist(df["age"], bins=20, color="skyblue", edgecolor="black")
    ax.set_xlabel("Age (scaled: age/10)")
    ax.set_ylabel("Count")
    st.pyplot(fig)

    # Histogram: Income
    st.markdown("### Income Distribution")
    fig2, ax2 = plt.subplots()
    ax2.hist(df["income"], bins=30, color="lightgreen", edgecolor="black")
    ax2.set_xlabel("Income (scaled: income/10,000)")
    ax2.set_ylabel("Count")
    st.pyplot(fig2)

    # Bar chart: Region
    st.markdown("### Region Counts")
    st.bar_chart(df["region"].value_counts())

    # Missing values heatmap
    st.markdown("### Missing Values Heatmap")
    fig3, ax3 = plt.subplots(figsize=(6, 3))
    sns.heatmap(df.isnull(), cbar=False, yticklabels=False, cmap="viridis")
    st.pyplot(fig3)

# ------------------------------------------------------------
# PAGE 4 — MEMORY USAGE
# ------------------------------------------------------------
elif page == "Memory Usage":
    st.subheader("Memory Usage Before Optimization")
    st.write(df.memory_usage(deep=True))

    st.subheader("Recommended Optimizations")
    st.write("""
    - Convert object columns to category  
    - Convert int64 to int16 where possible  
    - Convert float64 to float32  
    """)

# ------------------------------------------------------------
# PAGE 5 — EXPORT CLEANED DATA
# ------------------------------------------------------------
elif page == "Export Cleaned Data":
    st.subheader("Export Cleaned Dataset")

    df_clean = df.copy()
    categorical_cols = ["health", "adl", "region", "gender", "married", "employed", "insurance", "medicaid"]
    for col in categorical_cols:
        df_clean[col] = df_clean[col].astype("category")

    export_path = "../data_clean/NSMES1988new.csv"

    if st.button("Export Cleaned CSV"):
        df_clean.to_csv(export_path, index=False)
        st.success(f"Cleaned dataset exported successfully as {export_path}")
        st.write("You can now use this file for Session 2 and future assignments.")