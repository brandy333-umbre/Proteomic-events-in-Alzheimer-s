"""Noise check B (not applied as a filter): does any aptamer correlate with nothing?

Real CSF proteins share variation with other proteins; pure noise correlates with nothing.
Flags an aptamer if its strongest correlation with any other aptamer is no bigger than
that of a randomly shuffled aptamer (NULL_PCT percentile). Outcome and plot: results/qc/.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

N_NULL = 200    # shuffled aptamers used to measure what "chance" looks like
NULL_PCT = 99   # flag if best correlation is below this percentile of the shuffled ones
MARKERS = ["NEFL", "NPTX2", "YWHAG", "SMOC1", "MAPT", "NRGN", "GFAP", "CHI3L1", "TREM2", "APP"]

DATA = Path.home() / "fyp" / "data"
PROC = DATA / "processed"
FIGS = Path(__file__).resolve().parents[1] / "results" / "qc"
FIGS.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

df = pd.read_csv(PROC / "step3_log10.csv", low_memory=False)
analytes = pd.read_csv(next(DATA.glob("*analyte_information*.csv")), dtype=str).set_index("Analytes")
apt = df.columns[df.columns.str.fullmatch(r"X\d+\.\d+")]
vals = df[apt]

# Standardise each aptamer; missing values filled with its median (for this check only)
x = vals.fillna(vals.median()).to_numpy(dtype=np.float32)
with np.errstate(invalid="ignore", divide="ignore"):
    z = np.nan_to_num((x - x.mean(0)) / x.std(0))
n, p = z.shape


def best_abs_corr(block, self_idx=None):
    """Strongest absolute correlation of each column in `block` with any aptamer (excluding itself)."""
    c = np.abs(block.T @ z) / n
    if self_idx is not None:
        c[np.arange(len(self_idx)), self_idx] = 0
    return c.max(axis=1)


best = np.concatenate([best_abs_corr(z[:, i:i + 500], np.arange(i, min(i + 500, p)))
                       for i in range(0, p, 500)])

# Null: shuffle people within random aptamers, which destroys any real signal
cols = rng.choice(p, N_NULL, replace=False)
null_best = best_abs_corr(np.column_stack([rng.permutation(z[:, j]) for j in cols]))
threshold = np.percentile(null_best, NULL_PCT)

med = vals.median()
stats = pd.DataFrame({"median_log10": med, "spread": (vals - med).abs().median() * 1.4826,
                      "best_abs_corr": best}, index=apt)
stats = stats.join(analytes[["Target", "EntrezGeneSymbol", "NormGroup"]])
stats["noise_flag"] = stats["best_abs_corr"] <= threshold

n_flag = int(stats["noise_flag"].sum())
print(f"Chance level ({NULL_PCT}th percentile of shuffled aptamers): {threshold:.3f}")
print(f"Real aptamers' best correlation: median {np.median(best):.3f}, lowest {best.min():.3f}")
print(f"Flagged as noise: {n_flag} of {p} ({n_flag / p:.1%})")
print("Flagged per NormGroup:")
print(stats.groupby("NormGroup")["noise_flag"].agg(flagged="sum", total="count").to_string())
hits = stats[stats["EntrezGeneSymbol"].isin(MARKERS) & stats["noise_flag"]]
print("Known AD markers flagged:", ", ".join(hits["EntrezGeneSymbol"]) if len(hits) else "none")
if n_flag:
    print("\nFlagged aptamers (weakest first):")
    print(stats[stats["noise_flag"]].sort_values("best_abs_corr")[["Target", "median_log10", "best_abs_corr"]]
          .head(20).to_string())

# Plot: left = best correlation, real vs shuffled; right = signal vs spread with flagged in red
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
bins = np.linspace(0, 1, 101)
ax1.hist(best, bins=bins, alpha=0.6, density=True, label="aptamers")
ax1.hist(null_best, bins=bins, alpha=0.6, density=True, label="shuffled (chance)")
ax1.axvline(threshold, color="red", linestyle="--", label="threshold")
ax1.set_xlabel("Strongest |correlation| with any other aptamer")
ax1.set_ylabel("Density")
ax1.legend()
ok = stats[~stats["noise_flag"]]
fl = stats[stats["noise_flag"]]
ax2.scatter(ok["median_log10"], ok["spread"], s=4, alpha=0.3, color="grey", label="kept")
ax2.scatter(fl["median_log10"], fl["spread"], s=12, color="red", label="flagged")
for _, row in stats[stats["EntrezGeneSymbol"].isin(MARKERS)].iterrows():
    ax2.annotate(row["EntrezGeneSymbol"], (row["median_log10"], row["spread"]), fontsize=7)
ax2.set_xlabel("Median log10 RFU")
ax2.set_ylabel("Spread between people (robust SD)")
ax2.legend()
fig.tight_layout()
fig.savefig(FIGS / "noise_check_b_correlation.png", dpi=150)

stats.to_csv(PROC / "noise_check_b_flags.csv")
print(f"\nPlot: {FIGS / 'noise_check_b_correlation.png'}")
