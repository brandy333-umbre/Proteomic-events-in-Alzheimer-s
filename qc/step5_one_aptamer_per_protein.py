"""QC step 5: keep one aptamer per protein.

Where several aptamers measure the same protein (same UniProt ID), keep the one with the
highest median signal: it sits furthest above background, so it is measured most reliably.
The choice doesn't use diagnosis, so it can't bias the disease results.
"""
from pathlib import Path
import pandas as pd

MARKERS = ["NEFL", "NPTX2", "YWHAG", "SMOC1", "MAPT", "NRGN", "GFAP", "CHI3L1", "TREM2", "APP"]

DATA = Path.home() / "fyp" / "data"
PROC = DATA / "processed"
RESULTS = Path(__file__).resolve().parents[1] / "results" / "qc"
RESULTS.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(PROC / "step3_log10.csv", low_memory=False)
analytes = pd.read_csv(next(DATA.glob("*analyte_information*.csv")), dtype=str).set_index("Analytes")
apt = df.columns[df.columns.str.fullmatch(r"X\d+\.\d+")]
info = df.columns.difference(apt, sort=False)

# One row per aptamer: its protein, its median signal, and whether it is kept
table = analytes.loc[apt, ["UniProt", "EntrezGeneSymbol", "Target"]].copy()
table["median_log10"] = df[apt].median()
table["n_aptamers"] = table.groupby("UniProt")["UniProt"].transform("size")
table = table.sort_values(["UniProt", "median_log10"], ascending=[True, False])
table["kept"] = ~table.duplicated("UniProt")

# Agreement between each protein's top two aptamers (by signal)
top2 = table[table["n_aptamers"] > 1].groupby("UniProt").head(2)
r = pd.Series({u: df[g.index[0]].corr(df[g.index[1]], method="spearman")
               for u, g in top2.groupby("UniProt")})

kept = [a for a in apt if table.loc[a, "kept"]]
print(f"Aptamers: {len(apt)} -> proteins: {len(kept)}")
print(f"Proteins measured by more than one aptamer: {len(r)}")
print(f"Agreement of a protein's top two aptamers (Spearman): median {r.median():.2f}, "
      f"{(r < 0.3).sum()} proteins below 0.3")
print("\nKnown AD markers with more than one aptamer:")
m = table[table["EntrezGeneSymbol"].isin(MARKERS) & (table["n_aptamers"] > 1)]
print(m[["EntrezGeneSymbol", "median_log10", "kept"]].to_string())

table.to_csv(RESULTS / "step5_aptamer_choice.csv")
df[list(info) + kept].to_csv(PROC / "step5_one_per_protein.csv", index=False)
print(f"\nSaved {len(kept)} proteins -> {PROC / 'step5_one_per_protein.csv'}")
print(f"Which aptamer represents each protein -> {RESULTS / 'step5_aptamer_choice.csv'}")
