"""Generate paper figures from BrainIAC embeddings. Run from the repo root."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


WORK = Path("work")
OUT = WORK / "paper_figures"
BLUE, ORANGE, GRAY = "#0072B2", "#D55E00", "#68727C"


def load_visits():
    manifest = pd.read_csv(WORK / "embeddings_manifest.csv")
    keep = (
        manifest["embedding_ok"].astype(str).str.lower().eq("true")
        & manifest["embedding_path"].str.endswith("_brainiac_mean.npy")
    )
    groups = manifest.loc[keep].sort_values(["subject", "age", "session"]).groupby("subject")
    pairs = [visits for _, visits in groups if len(visits) == 2]
    vectors = np.stack([
        [np.load(path, allow_pickle=False) for path in visits["embedding_path"]]
        for visits in pairs
    ])
    scores = np.stack([visits["eswan"].to_numpy(dtype=float) for visits in pairs])
    return vectors[:, 0].astype(float), vectors[:, 1].astype(float), scores[:, 0], scores[:, 1]


def title(ax, letter, caption):
    ax.set_title(f"{letter}   {caption}", loc="left", pad=9)


def save(fig, name):
    fig.savefig(OUT / f"{name}.svg")
    fig.savefig(OUT / f"{name}.png", dpi=400)
    plt.close(fig)


def plot_cohort(first, last):
    n = len(first)
    delta = last - first
    distance = np.linalg.norm(delta, axis=1)
    X = np.vstack([first, last])
    X -= X.mean(axis=0)
    _, singular, basis = np.linalg.svd(X, full_matrices=False)
    pc = X @ basis[:2].T
    var = singular**2 / np.sum(singular**2)
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.9), layout="constrained")
    a, b, c, d = axes.flat
    for i in range(n):
        a.plot(*pc[[i, i + n]].T, color=GRAY, alpha=.45, lw=.65)
    a.scatter(*pc[:n].T, s=15, color=BLUE, label="Visit 1")
    a.scatter(*pc[n:].T, s=18, color=ORANGE, marker="^", label="Visit 2")
    a.set(xlabel=f"PC1 ({var[0]:.1%})", ylabel=f"PC2 ({var[1]:.1%})")
    a.legend(frameon=False)
    title(a, "A", "Cohort PCA")

    f = first / np.linalg.norm(first, axis=1, keepdims=True)
    l = last / np.linalg.norm(last, axis=1, keepdims=True)
    within = 1 - (f * l).sum(axis=1)
    between = 1 - (l @ l.T)[np.triu_indices(n, 1)]
    for values, color, style, label in (
        (between, BLUE, "--", "Different subjects, visit 2"),
        (within, ORANGE, "-", "Same subject, across visits"),
    ):
        b.step(np.sort(values), np.arange(1, len(values) + 1) / len(values),
               where="post", color=color, ls=style, label=label)
    b.set(xscale="log", xlabel="Cosine distance", ylabel="Cumulative fraction")
    b.legend(frameon=False)
    title(b, "B", "Within- and between-subject distance")

    c.plot(np.arange(1, n + 1), np.sort(distance), "o-", color=BLUE, ms=2.5, lw=1)
    c.axhline(np.median(distance), color=GRAY, ls="--", lw=.8,
              label=f"Median {np.median(distance):.2f}")
    c.set(xlabel="Subject rank", ylabel="Euclidean distance")
    c.legend(frameon=False)
    title(c, "C", "Visit-to-visit embedding change")
    d.plot(np.sqrt(np.mean(delta**2, axis=0)), color=BLUE, lw=.65)
    d.set(xlabel="Embedding coordinate", ylabel="RMS change")
    title(d, "D", "Change by embedding coordinate")
    save(fig, "embedding_cohort")


def plot_performance(first, last, prior, y):
    delta = last - first
    X = np.column_stack([last, delta])
    n = len(y)
    alphas = np.logspace(-2, 5, 15)
    preds, means = np.empty((5, n)), np.empty((5, n))
    differences, selected = [], []
    for seed in range(5):
        folds = np.empty(n, dtype=int)
        folds[np.random.default_rng(seed).permutation(n)] = np.arange(n) % 5
        for fold in range(5):
            test = folds == fold
            train = ~test
            model = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
            model.fit(X[train], y[train])
            prediction = model.predict(X[test])
            baseline = y[train].mean()
            preds[seed, test] = prediction
            means[seed, test] = baseline
            differences.append(np.abs(y[test] - prediction).mean()
                               - np.abs(y[test] - baseline).mean())
            selected.append(model[-1].alpha_)

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.9), layout="constrained")
    a, b, c, d = axes.flat
    limits = (min(y.min(), preds.min()) - 2, max(y.max(), preds.max()) + 2)
    a.plot(limits, limits, "--", color=GRAY, lw=.85)
    a.scatter(y, means.mean(0), s=20, marker="x", color=ORANGE, label="Fold mean")
    a.scatter(y, preds.mean(0), s=15, color=BLUE, alpha=.75, label="MRI ridge")
    a.set(xlabel="Observed final E-SWAN score", ylabel="Held-out prediction",
          xlim=limits, ylim=limits)
    a.legend(frameon=False)
    title(a, "A", "Observed vs. predicted score")

    differences = np.sort(differences)
    rank = np.arange(1, len(differences) + 1)
    colors = np.where(differences > 0, ORANGE, BLUE)
    b.axhline(0, color=GRAY, lw=.8)
    b.vlines(rank, 0, differences, colors=colors, lw=1.1)
    b.scatter(rank, differences, c=colors, s=13)
    b.set(xlabel="Held-out fold rank", ylabel="MAE difference (ridge minus mean)")
    title(b, "B", "MRI ridge vs. mean by fold")

    distance = np.linalg.norm(delta, axis=1)
    score_delta = np.abs(y - prior)
    r = np.corrcoef(distance, score_delta)[0, 1]
    c.scatter(distance, score_delta, color=BLUE, s=17, alpha=.75)
    c.text(.96, .96, f"Pearson r = {r:.2f}", transform=c.transAxes, ha="right", va="top")
    c.set(xlabel="Euclidean embedding distance", ylabel="Absolute E-SWAN change")
    title(c, "C", "MRI change vs. symptom change")

    counts = [np.count_nonzero(np.isclose(selected, alpha)) for alpha in alphas]
    d.bar(np.log10(alphas), counts, width=.34, color=[BLUE] * (len(alphas) - 1) + [ORANGE])
    d.set(xlabel="Ridge penalty, log10(alpha)", ylabel="Number of outer folds",
          xticks=[-2, 0, 2, 4, 5])
    title(d, "D", "Selected ridge penalty")
    save(fig, "embedding_performance")
    print(f"MRI ridge MAE {np.abs(preds - y).mean():.2f}, "
          f"fold mean MAE {np.abs(means - y).mean():.2f}")


def plot_example():
    subject = "sub-20139"
    root = WORK / "embeddings" / subject
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 4.7), sharex=True, layout="constrained")
    for ax, letter, suffix, caption in zip(
        axes, "AB", ("", "_mean"), ("Original first-patch embedding", "Current mean-pooled embedding")
    ):
        for visit, color, style in ((1, BLUE, "-"), (2, ORANGE, "--")):
            vector = np.load(root / f"{subject}_ses-{visit}_brainiac{suffix}.npy", allow_pickle=False)
            ax.plot(vector, color=color, lw=.65, ls=style, label=f"Visit {visit}")
        ax.set_ylabel("Embedding value")
        title(ax, letter, caption)
    axes[0].legend(frameon=False, loc="upper right", ncols=2)
    axes[-1].set(xlabel="Embedding coordinate", xlim=(0, 767))
    save(fig, "embedding_example")


if __name__ == "__main__":
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
        "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "axes.grid": True, "grid.alpha": .22,
        "svg.fonttype": "none", "savefig.facecolor": "white",
    })
    OUT.mkdir(parents=True, exist_ok=True)
    first, last, prior, final = load_visits()
    plot_cohort(first, last)
    plot_performance(first, last, prior, final)
    plot_example()
