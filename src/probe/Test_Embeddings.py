from sklearn.metrics.pairwise import cosine_similarity

data = pd.read_csv(WORK_DIR / "embeddings_manifest.csv")
data = data[data.embedding_ok == True]

X = np.stack([
    np.load(path).reshape(-1)
    for path in data.embedding_path
])

print("Embedding shape:", X.shape)
print("NaN or Inf:", ~np.isfinite(X).all())
print("Average feature std:", X.std(axis=0).mean())
print("Embedding norm range:",
      np.linalg.norm(X, axis=1).min(),
      np.linalg.norm(X, axis=1).max())

S = cosine_similarity(X)

same_subject = (
    data.subject.to_numpy()[:, None]
    == data.subject.to_numpy()[None, :]
)

off_diagonal = ~np.eye(len(X), dtype=bool)

print("Same participant similarity:",
      S[same_subject & off_diagonal].mean())

print("Different participant similarity:",
      S[~same_subject].mean())