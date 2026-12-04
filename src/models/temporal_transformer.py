"""Participant-level cross-validated temporal transformer and time ablation.

Run: python -m src.models.temporal_transformer
"""
import argparse
import copy
import random

import numpy as np
import torch
from sklearn.decomposition import PCA
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import SEEDS, K_FOLDS
from src.data.from_manifest import main as build_model_index
from src.data.cohort import build_cohort, load_embeddings
from src.eval.folds import load_folds
from src.eval.harness import save_preds, summarize


class TemporalTransformer(nn.Module):
    def __init__(self, embedding_dim=768, width=64, heads=4, dropout=0.2, use_time=True):
        super().__init__()
        self.use_time = use_time
        self.scan = nn.Sequential(nn.Linear(embedding_dim, width), nn.LayerNorm(width), nn.GELU())
        self.time = nn.Sequential(nn.Linear(2, width), nn.Tanh()) if use_time else None
        layer = nn.TransformerEncoderLayer(width, heads, width * 2, dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

    def forward(self, scans, times, valid):
        x = self.scan(scans)
        if self.use_time:
            x = x + self.time(times)
        # Even the no-time model retains the visit sequence order through the final-token readout.
        x = self.encoder(x, src_key_padding_mask=~valid)
        last = valid.long().sum(dim=1) - 1
        return self.head(x[torch.arange(x.shape[0], device=x.device), last]).squeeze(-1)


def arrays(cohort, embeddings):
    n = len(cohort)
    length = int(cohort.n_visits.max())
    dim = len(next(iter(embeddings.values())))
    scans = np.zeros((n, length, dim), np.float32)
    times = np.zeros((n, length, 2), np.float32)
    valid = np.zeros((n, length), bool)
    for i, row in enumerate(cohort.itertuples()):
        ages = np.asarray(row.ages, np.float32)
        for j, session in enumerate(row.sessions):
            scans[i, j] = embeddings[(row.sub, session)]
            times[i, j] = [ages[j] / 20, (ages[j] - ages[0]) / 5]
            valid[i, j] = True
    return scans, times, valid


def fit_predict(scans, times, valid, y, train, test, seed, use_time,
                epochs=120, patience=20, batch_size=16, device="cpu", regularized=False,
                pca_dim=None):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    order = rng.permutation(np.flatnonzero(train))
    n_val = max(1, round(len(order) * 0.2))
    fit_idx, val_idx = order[n_val:], order[:n_val]
    if len(fit_idx) < 2:
        raise ValueError("At least three training participants are required")
    # All transforms are estimated from the inner training participants only.
    values = scans[fit_idx][valid[fit_idx]]
    mean, sd = values.mean(axis=0), values.std(axis=0).clip(min=1e-6)
    y_mean, y_sd = y[fit_idx].mean(), max(y[fit_idx].std(), 1e-6)
    normalized = np.clip((scans - mean) / sd, -10, 10).astype(np.float32)
    if pca_dim is not None:
        # The unsupervised projection is learned only from inner-training scans.
        pca = PCA(n_components=pca_dim, svd_solver="full")
        pca.fit(normalized[fit_idx][valid[fit_idx]])
        normalized = pca.transform(normalized.reshape(-1, scans.shape[-1]))
        normalized = normalized.reshape(scans.shape[0], scans.shape[1], pca_dim)
        component_sd = normalized[fit_idx][valid[fit_idx]].std(axis=0).clip(min=1e-6)
        normalized = np.clip(normalized / component_sd, -10, 10).astype(np.float32)
    x = torch.from_numpy(normalized).to(device)
    t = torch.from_numpy(times).to(device)
    mask = torch.from_numpy(valid).to(device)
    target = torch.from_numpy(((y - y_mean) / y_sd).astype(np.float32)).to(device)
    model = TemporalTransformer(embedding_dim=x.shape[-1],
                                width=16 if regularized else 64,
                                dropout=0.4 if regularized else 0.2,
                                use_time=use_time).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    loader = DataLoader(TensorDataset(torch.as_tensor(fit_idx)), batch_size=batch_size, shuffle=True)
    best, best_loss, stale = None, float("inf"), 0
    for _ in range(epochs):
        model.train()
        for (idx,) in loader:
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(x[idx], t[idx], mask[idx]), target[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = nn.functional.mse_loss(model(x[val_idx], t[val_idx], mask[val_idx]), target[val_idx]).item()
        if val_loss < best_loss - 1e-5:
            best, best_loss, stale = copy.deepcopy(model.state_dict()), val_loss, 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best)
    model.eval()
    with torch.no_grad():
        pred = model(x[test], t[test], mask[test]).cpu().numpy()
        if regularized:
            # Choose how much to trust the model using only the inner validation set.
            # Zero is the training-set mean; one is the unshrunk transformer.
            val_pred = model(x[val_idx], t[val_idx], mask[val_idx]).cpu().numpy()
            denom = float(np.dot(val_pred, val_pred))
            weight = np.clip(float(np.dot(val_pred, target[val_idx].cpu().numpy())) /
                             max(denom, 1e-8), 0.0, 1.0)
            pred *= weight
    return pred * y_sd + y_mean


def run(seeds=SEEDS, device="cpu", epochs=120):
    build_model_index()
    embeddings = load_embeddings()
    cohort = build_cohort(embeddings)
    subs = cohort["sub"].to_numpy()
    y = cohort["y"].to_numpy(dtype=np.float32)
    scans, times, valid = arrays(cohort, embeddings)
    for seed in seeds:
        folds = load_folds(seed, subs)
        for name, use_time, regularized, pca_dim in [("temporal_transformer", True, False, None),
                                                     ("temporal_transformer_no_time", False, False, None),
                                                     ("temporal_transformer_regularized", True, True, None),
                                                     ("temporal_transformer_pca", True, True, 16)]:
            predictions = np.full(len(subs), np.nan, np.float32)
            for fold in range(K_FOLDS):
                train, test = folds != fold, folds == fold
                if test.any():
                    predictions[test] = fit_predict(scans, times, valid, y, train, test,
                                                    seed * 100 + fold, use_time,
                                                    epochs=epochs, device=device,
                                                    regularized=regularized, pca_dim=pca_dim)
            if not np.isfinite(predictions).all():
                raise ValueError("Missing or non-finite predictions")
            save_preds(name, seed, subs, y, predictions)
    return summarize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(run(args.seeds, args.device, args.epochs).to_string(index=False))
