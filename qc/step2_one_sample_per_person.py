"""QC step 2: keep one CSF sample per person (their earliest).

Same-day duplicates: keep the sample with fewer missing values.
Later samples are saved separately for validation.
"""
from pathlib import Path
import pandas as pd

PROC = Path.home() / "fyp" / "data" / "processed"
df = pd.read_csv(PROC / "step1_human_proteins.csv", low_memory=False)

print(f"Samples: {len(df)}, people: {df['RID'].nunique()}")
print("Samples per visit:")
print(df["VISCODE2"].value_counts(dropna=False).to_string())

no_rid = df["RID"].isna()
if no_rid.any():
    print(f"Dropping {no_rid.sum()} samples with no RID")
    df = df[~no_rid]

df["EXAMDATE"] = pd.to_datetime(df["EXAMDATE"], format="mixed", errors="coerce")
print(f"Samples with no usable EXAMDATE: {df['EXAMDATE'].isna().sum()}")
print(f"People with more than one sample: {(df['RID'].value_counts() > 1).sum()}")

# Earliest sample per person (no date sorts last); same-day ties go to the one with fewer missing values
order = pd.DataFrame({"RID": df["RID"], "EXAMDATE": df["EXAMDATE"], "n_missing": df.isna().sum(axis=1)})
df = df.loc[order.sort_values(["RID", "EXAMDATE", "n_missing"]).index]
first = df.drop_duplicates("RID", keep="first")
repeats = df.drop(first.index)
same_day = repeats.merge(first[["RID", "EXAMDATE"]], on=["RID", "EXAMDATE"])
print(f"Repeat samples taken on the same day as the kept one: {len(same_day)}")

first.to_csv(PROC / "step2_one_per_person.csv", index=False)
repeats.to_csv(PROC / "step2_repeat_samples.csv", index=False)
print(f"\nKept {len(first)} samples (one per person); set aside {len(repeats)} later samples")
