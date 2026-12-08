"""Noise check A (not applied as a filter): are any aptamers 'low and flat'?

Idea: background would show low signal AND little variation between people.
Flags aptamers in the bottom LOW_PCT on both. Outcome and plot: results/qc/.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

LOW_PCT = 0.10
MARKERS = ["NEFL", "NPTX2", "YWHAG", "SMOC1", "MAPT", "NRGN", "GFAP", "CHI3L1", "TREM2", "APP"]

DATA = Path.home() / "fyp" / "data"
PROC = DATA / "processed"
FIGS = Path(__file__).resolve().parents[1] / "results" / "qc"
FIGS.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(PROC / "step3_log10.csv", low_memory=False)
analytes = pd.read_csv(next(DATA.glob("*analyte_information*.csv")), dtype=str).set_index("Analytes")
apt = df.columns[df.columns.str.fullmatch(r"X\d+\.\d+")]
vals = df[apt]

# Signal level and robust spread between people (median absolute deviation, scaled to match an SD)
med = vals.median()
spread = (vals - med).abs().median() * 1.4826
stats = pd.DataFrame({"median_log10": med, "spread": spread, "pct_missing": vals.isna().mean()})
stats = stats.join(analytes[["Target", "EntrezGeneSymbol", "NormGroup"]])
stats["noise_flag"] = (med <= med.quantile(LOW_PCT)) & (spread <= spread.quantile(LOW_PCT))

n_flag = stats["noise_flag"].sum()
print(f"Aptamers: {len(stats)}, flagged as noise: {n_flag} ({n_flag / len(stats):.1%})")
print(f"Correlation between signal and spread (Spearman): {med.corr(spread, method='spearman'):.2f}")
print("Flagged per NormGroup:")
print(stats.groupby("NormGroup")["noise_flag"].agg(flagged="sum", total="count").to_string())
hits = stats[stats["EntrezGeneSymbol"].isin(MARKERS) & stats["noise_flag"]]
print("Known AD markers flagged:", ", ".join(hits["EntrezGeneSymbol"]) if len(hits) else "none")

# Plot: signal vs spread, coloured by NormGroup, flagged circled, known markers labelled
fig, ax = plt.subplots(figsize=(7, 5))
for group, sub in stats.groupby("NormGroup"):
    ax.scatter(sub["median_log10"], sub["spread"], s=4, alpha=0.4, label=group)
f = stats[stats["noise_flag"]]
ax.scatter(f["median_log10"], f["spread"], s=12, facecolors="none", edgecolors="red", label="flagged")
for _, row in stats[stats["EntrezGeneSymbol"].isin(MARKERS)].iterrows():
    ax.annotate(row["EntrezGeneSymbol"], (row["median_log10"], row["spread"]), fontsize=7)
ax.set_xlabel("Median log10 RFU")
ax.set_ylabel("Spread between people (robust SD)")
ax.legend()
fig.tight_layout()
fig.savefig(FIGS / "noise_check_a_signal_spread.png", dpi=150)

stats.to_csv(PROC / "noise_check_a_flags.csv")
print(f"\nPlot: {FIGS / 'noise_check_a_signal_spread.png'}")
