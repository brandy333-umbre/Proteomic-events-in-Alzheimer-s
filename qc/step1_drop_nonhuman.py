"""QC step 1: keep only human protein aptamers."""
from pathlib import Path
import pandas as pd

DATA = Path.home() / "fyp" / "data"
OUT = DATA / "processed"
OUT.mkdir(exist_ok=True)


def find(pattern):
    files = sorted(DATA.glob(pattern))
    if len(files) != 1:
        raise SystemExit(f"Expected 1 file matching {pattern} in {DATA}, found {len(files)}")
    return files[0]


matrix = pd.read_csv(find("*SOMAscan7k_Protein_matrix*.csv"), low_memory=False)
analytes = pd.read_csv(find("*analyte_information*.csv"), dtype=str)

# Aptamer columns are the ones listed in the analyte file; the rest are sample info (RID, PlateId...)
all_aptamers = set(analytes["Analytes"])
aptamer_cols = [c for c in matrix.columns if c in all_aptamers]
info_cols = [c for c in matrix.columns if c not in all_aptamers]

human = analytes[(analytes["Type"] == "Protein") & (analytes["Organism"] == "Human")]
keep_cols = [c for c in aptamer_cols if c in set(human["Analytes"])]

dropped = analytes[analytes["Analytes"].isin(set(aptamer_cols) - set(keep_cols))]
print("Dropped:")
print(dropped[["Analytes", "Target", "Organism", "Type"]].to_string(index=False))
print(f"\nSamples: {len(matrix)}")
print(f"Aptamers in matrix: {len(aptamer_cols)} -> kept {len(keep_cols)}")
print(f"Sample-info columns: {info_cols}")

matrix[info_cols + keep_cols].to_csv(OUT / "step1_human_proteins.csv", index=False)
print(f"\nSaved to {OUT / 'step1_human_proteins.csv'}")
