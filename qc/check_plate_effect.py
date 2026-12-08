"""Plate check (first half of QC step 6): is there a plate (batch) effect in the protein values?

PCA summarises all proteins into a few scores per person. If people group by plate, the
plate effect is large and step 6 must correct for it. Also measures how much of each
protein's variation plate explains, compared with chance (shuffled plate labels).
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import f_oneway
from sklearn.decomposition import PCA

DATA = Path.home() / "fyp" / "data"
PROC = DATA / "processed"
RESULTS = Path(__file__).resolve().parents[1] / "results" / "qc"
RESULTS.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

df = pd.read_csv(PROC / "step5_one_per_protein.csv", low_memory=False)
df = df[df["PlateId"].notna()]
prot = df.columns[df.columns.str.fullmatch(r"X\d+\.\d+")]
plate = df["PlateId"].astype(str).to_numpy()

# Standardise each protein (missing values filled with its median, for this check only)
x = df[prot].fillna(df[prot].median())
z = ((x - x.mean()) / x.std()).fillna(0).to_numpy()
pca = PCA(n_components=10, random_state=0)
scores = pca.fit_transform(z)


def plate_r2(values, labels):
    """Share of each column's variance explained by plate (between-plate / total sum of squares)."""
    v = pd.DataFrame(values)
    means = v.groupby(labels).transform("mean")
    return ((means - v.mean()) ** 2).sum() / ((v - v.mean()) ** 2).sum()


print(f"People: {len(df)}, plates: {len(set(plate))}, proteins: {len(prot)}")
print("\nPC   variance explained   plate explains   p-value")
for i in range(5):
    r2 = plate_r2(scores[:, [i]], plate).iloc[0]
    p = f_oneway(*[scores[plate == g, i] for g in np.unique(plate)]).pvalue
    print(f"PC{i + 1}  {pca.explained_variance_ratio_[i]:>17.1%}  {r2:>15.1%}  {p:>8.2g}")

per_protein = plate_r2(z, plate)
null = [plate_r2(z, rng.permutation(plate)).median() for _ in range(20)]
print(f"\nPlate explains a median {per_protein.median():.1%} of each protein's variance "
      f"(chance, from 20 plate shuffles: {np.median(null):.1%}, highest {max(null):.1%})")
print(f"Proteins where plate explains over 20%: {(per_protein > 0.2).sum()}")

# Plot: people on PC1/PC2 coloured by plate; PC1 per plate
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
ax1.scatter(scores[:, 0], scores[:, 1], c=pd.factorize(plate)[0], cmap="tab20", s=8, alpha=0.7)
ax1.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%} of variance)")
ax1.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%} of variance)")
ax1.set_title("People, coloured by plate")
order = pd.Series(scores[:, 0]).groupby(plate).median().sort_values().index
ax2.boxplot([scores[plate == g, 0] for g in order], showfliers=False)
ax2.set_xticks([])
ax2.set_xlabel("Plate (sorted by median PC1)")
ax2.set_ylabel("PC1")
ax2.set_title("PC1 by plate")
fig.tight_layout()
fig.savefig(RESULTS / "plate_pca.png", dpi=150)
print(f"\nPlot: {RESULTS / 'plate_pca.png'}")
