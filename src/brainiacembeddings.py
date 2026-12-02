
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import Dataset, DataLoader

# Paths
PROJECT_DIR = Path(__file__).resolve().parents[1]
BRAINIAC_SRC = PROJECT_DIR / "BrainIAC" / "src"
CHECKPOINT = BRAINIAC_SRC / "checkpoints" / "BrainIAC.ckpt"

sys.path.insert(0, str(BRAINIAC_SRC))

from load_brainiac import load_brainiac
from dataset import get_validation_transform

# Settings
BATCH_SIZE = 1
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ScanDataset(Dataset):
    def __init__(self, data, transform):
        self.data = data.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        path = self.data.iloc[idx].preproc_path
        image = self.transform({"image": str(path)})["image"]
        return image, idx


def _embedding_is_current(path, source, checkpoint):
    path = Path(path)
    if not path.is_file() or path.stat().st_mtime_ns < max(
        Path(source).stat().st_mtime_ns, checkpoint.stat().st_mtime_ns
    ):
        return False
    try:
        embedding = np.load(path, allow_pickle=False)
        return embedding.shape == (768,) and np.isfinite(embedding).all()
    except (OSError, ValueError, EOFError):
        return False


def extract(work_dir: Path, checkpoint: Path = CHECKPOINT, *, force: bool = False):
    data = pd.read_csv(
        work_dir / "manifest_preproc.csv",
        dtype={"subject": str, "session": str}
    )

    data = data[data.qc_ok.astype(str).str.lower().isin(["true", "1", "yes"])].copy()
    data = data.reset_index(drop=True)

    if data.preproc_path.str.endswith("_desc-preproc_T1w.nii.gz").any():
        raise SystemExit("Run preprocessing first to replace legacy resized and normalized inputs.")

    data["embedding_path"] = [
        str(work_dir / "embeddings" / row.subject /
            f"{row.subject}_{row.session}_brainiac_mean.npy")
        for row in data.itertuples()
    ]

    current = [
        not force and _embedding_is_current(row.embedding_path, row.preproc_path, checkpoint)
        for row in data.itertuples()
    ]
    pending = data.loc[np.logical_not(current)].copy()

    print(f"Found {len(data)} scans, {len(pending)} need extraction")

    if not pending.empty:
        model = load_brainiac(str(checkpoint), str(DEVICE)).eval()
        transform = get_validation_transform(image_size=(96, 96, 96))

        dataset = ScanDataset(pending, transform)
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

        with torch.inference_mode():
            for images, indices in loader:
                images = images.to(DEVICE, dtype=torch.float32)
                patch_tokens, _ = model.backbone(images)
                embeddings = patch_tokens.mean(dim=1).cpu().numpy()
                if embeddings.shape != (len(indices), 768) or not np.isfinite(embeddings).all():
                    raise RuntimeError("BrainIAC returned invalid embeddings")

                for idx, embedding in zip(indices.tolist(), embeddings):
                    path = Path(dataset.data.iloc[idx].embedding_path)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(path, embedding.astype(np.float32))
                    print(f"Saved {path}")

    data["embedding_ok"] = data.embedding_path.map(lambda p: Path(p).exists())
    data.to_csv(work_dir / "embeddings_manifest.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract mean-pooled BrainIAC embeddings")
    parser.add_argument("--config", type=Path, default=PROJECT_DIR / "config.yaml")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--force", action="store_true", help="regenerate embeddings")
    args = parser.parse_args()
    with args.config.open() as config_file:
        config = yaml.safe_load(config_file)
    extract(Path(config["out_dir"]), args.checkpoint, force=args.force)
