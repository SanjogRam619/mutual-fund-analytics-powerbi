import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv("comprehensive_mutual_funds_data.csv")

numeric_cols = ["min_sip","min_lumpsum","expense_ratio","fund_size_cr","fund_age_yr",
                "sortino","alpha","sd","beta","sharpe","risk_level","rating",
                "returns_1yr","returns_3yr","returns_5yr"]

for c in numeric_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

print("Shape:", df.shape)
print("\nMissing values:\n", df.isna().sum())
print("\nDuplicates:", df.duplicated().sum())

# Median imputation for risk metrics
for c in ["sortino","alpha","sd","beta","sharpe"]:
    df[c] = df[c].fillna(df[c].median())

# Scoring universe: requires 1Y and 3Y returns
score = df.dropna(subset=["returns_1yr","returns_3yr"]).copy()

for c in ["returns_3yr","expense_ratio","fund_age_yr","returns_1yr","risk_level"]:
    score[c+"_norm"] = MinMaxScaler().fit_transform(score[[c]])

median_age = score["fund_age_yr"].median()
max_distance = max(abs(score["fund_age_yr"] - median_age).max(), 1)

score["age_moderate_score"] = 1 - abs(score["fund_age_yr"] - median_age) / max_distance
score["expense_score"] = 1 - score["expense_ratio_norm"]
score["risk_score"] = 1 - score["risk_level_norm"]
score["positive_1yr_score"] = score["returns_1yr_norm"].clip(lower=0)

score["fund_score"] = (
    0.35*score["returns_3yr_norm"] +
    0.20*score["expense_score"] +
    0.15*score["age_moderate_score"] +
    0.15*score["positive_1yr_score"] +
    0.15*score["risk_score"]
) * 100

score = score.sort_values("fund_score", ascending=False).reset_index(drop=True)
score["rank"] = np.arange(1, len(score)+1)

top30 = score.head(30)
top30.to_excel("Top_30_Mutual_Funds.xlsx", index=False)

print("\nTop 30 funds saved.")
print(top30[["rank","scheme_name","category","returns_1yr",
             "returns_3yr","expense_ratio","risk_level","fund_score"]])
