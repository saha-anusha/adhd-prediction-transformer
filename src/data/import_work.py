"""Convert the existing work/ outputs to the shared modeling interface."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ROOT, LABELS_CSV, EMB_DIR, EMB_INDEX


def import_work(work_dir=ROOT / "work"):
    work_dir = Path(work_dir)
    manifest = pd.read_csv(work_dir / "embeddings_manifest.csv")
    rows = []
    for row in manifest.itertuples():
        if not row.qc_ok:
            continue
        path = work_dir / "embeddings" / row.subject / f"{row.subject}_{row.session}_brainiac.npy"
        if not path.exists():
            continue
        embedding = np.load(path)
        if embedding.shape != (768,) or not np.isfinite(embedding).all():
            continue
        rows.append((row.subject, row.session, float(row.age), float(row.eswan), str(path.resolve())))
    if not rows:
        raise ValueError(f"No usable embeddings found in {work_dir}")
    frame = pd.DataFrame(rows, columns=["sub", "ses", "age", "y", "path"])
    if frame.duplicated(["sub", "ses"]).any():
        raise ValueError("Duplicate subject/session rows in embedding manifest")
    LABELS_CSV.parent.mkdir(parents=True, exist_ok=True)
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    frame[["sub", "ses", "age", "y"]].to_csv(LABELS_CSV, index=False)
    frame[["sub", "ses", "path"]].to_csv(EMB_INDEX, index=False)
    return frame


if __name__ == "__main__":
    frame = import_work()
    print(f"Imported {len(frame)} visits from {frame.sub.nunique()} participants")
