"""Build data/labels.csv and data/embeddings/index.csv from the preprocessed manifest
and the fixed mean-pooled BrainIAC embeddings (commit f935621).

python -m src.data.from_manifest
"""
import os

import pandas as pd

from src.config import ROOT, LABELS_CSV, EMB_INDEX

MANIFEST = ROOT / "work" / "manifest_preproc.csv"
EMB_ROOT = ROOT / "work" / "embeddings"


def main():
    m = pd.read_csv(MANIFEST)
    m = m[m["qc_ok"].astype(str).str.lower() == "true"].copy()
    m["path"] = [str(EMB_ROOT / r.subject / f"{r.subject}_{r.session}_brainiac_mean.npy")
                 for r in m.itertuples()]
    missing = ~m["path"].map(os.path.exists)
    if missing.any():
        print(f"Skipping {missing.sum()} scans with no embedding file")
    m = m[~missing].dropna(subset=["age", "eswan"])

    LABELS_CSV.parent.mkdir(parents=True, exist_ok=True)
    (m[["subject", "session", "age", "eswan"]]
     .rename(columns={"subject": "sub", "session": "ses", "eswan": "y"})
     .to_csv(LABELS_CSV, index=False))
    EMB_INDEX.parent.mkdir(parents=True, exist_ok=True)
    (m.rename(columns={"subject": "sub", "session": "ses"})[["sub", "ses", "path"]]
     .to_csv(EMB_INDEX, index=False))
    print(f"{m['subject'].nunique()} subjects, {len(m)} scans")


if __name__ == "__main__":
    main()
