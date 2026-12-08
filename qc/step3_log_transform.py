"""QC step 3: log10-transform the aptamer values (RFU)."""
from pathlib import Path
import numpy as np
import pandas as pd

PROC = Path.home() / "fyp" / "data" / "processed"
df = pd.read_csv(PROC / "step2_one_per_person.csv", low_memory=False)

# Aptamer columns look like X10000.28; everything else is sample info
apt = df.columns[df.columns.str.fullmatch(r"X\d+\.\d+")]
info = df.columns.difference(apt, sort=False)
vals = df[apt]

non_positive = (vals <= 0).sum().sum()
if non_positive:
    print(f"Warning: {non_positive} values <= 0 can't be logged; set to missing")
    vals = vals.where(vals > 0)

logged = np.log10(vals)

print(f"Aptamers transformed: {len(apt)}, samples: {len(df)}")
print(f"Missing values: {logged.isna().sum().sum()} ({logged.isna().mean().mean():.2%})")
print(f"Median skewness across aptamers: before {vals.skew().median():.2f}, after {logged.skew().median():.2f}")

pd.concat([df[info], logged], axis=1).to_csv(PROC / "step3_log10.csv", index=False)
print(f"\nSaved to {PROC / 'step3_log10.csv'}")
