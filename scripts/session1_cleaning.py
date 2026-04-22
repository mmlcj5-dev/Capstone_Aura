# ------------------------------------------------------------
# 1. IMPORT LIBRARIES
# ------------------------------------------------------------
import pandas as pd
import numpy as np

# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------
df = pd.read_csv("NSMES1988.csv")   # update path if needed

df.head()

# ------------------------------------------------------------
# 3. INSPECT DATA
# ------------------------------------------------------------
print("Shape:", df.shape)
print("\nInfo:")
df.info()

print("\nDescribe:")
df.describe(include='all')

# ------------------------------------------------------------
# 4. CHECK FOR MISSING VALUES
# ------------------------------------------------------------
df.isnull().sum()

# ------------------------------------------------------------
# 5. DATA TYPE & RANGE COMMENTS
# ------------------------------------------------------------
print("Age stats:")
print(df['age'].describe())

print("\nIncome stats:")
print(df['income'].describe())

# ------------------------------------------------------------
# 6. EXPORT TO JSON
# ------------------------------------------------------------
df.to_json("NSMES1988.json", orient="records")

# ------------------------------------------------------------
# 7. MEMORY USAGE & OPTIMIZATION
# ------------------------------------------------------------
df.memory_usage(deep=True)

# Example optimizations:
categorical_cols = ['gender', 'region', 'married', 'insurance', 'employed', 'medicaid', 'health', 'adl']
for col in categorical_cols:
    df[col] = df[col].astype('category')

df['age'] = df['age'].astype('float32')
df['income'] = df['income'].astype('float32')

# ------------------------------------------------------------
# 8. RECOMMENDED PRE-ANALYSIS CHANGES
# ------------------------------------------------------------
# (Markdown cell for your written recommendations)

# ------------------------------------------------------------
# 9. EXPORT CLEANED CSV
# ------------------------------------------------------------
df.to_csv("NSMES1988new.csv", index=False)

# ------------------------------------------------------------
# 10. VISUAL OBSERVATION REPORT
# ------------------------------------------------------------
# (Markdown cell for your written observations)