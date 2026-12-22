import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def top_k(S, k=100):
    np.fill_diagonal(S, 0)
    idx = np.argpartition(-S, k, axis=1)[:, :k]
    val = np.clip(np.take_along_axis(S, idx, 1), 0, None)
    rows = np.repeat(np.arange(len(S)), k)
    M = csr_matrix((val.ravel(), (rows, idx.ravel())), shape=S.shape, dtype=np.float32)
    M.eliminate_zeros()
    return M

def build(movies, ratings, tags, min_count=20):
    m = movies.reset_index(drop=True).copy()
    # Content: title + genres + tags -> TF-IDF
    tag_text = tags.groupby("movieId").tag.apply(lambda s: " ".join(s.astype(str)))
    text = (m.title.str.replace(r"\(\d{4}\)", "", regex=True) + " "
            + m.genres.str.replace("-", "", regex=False).str.replace("|", " ", regex=False)
            + " " + m.movieId.map(tag_text).fillna(""))
    tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    X = tfidf.fit_transform(text.str.lower())
    content = top_k(cosine_similarity(X).astype(np.float32))
    # Collaborative: item-based, user-mean centred; missing rating = 0 (neutral)
    pos = pd.Series(m.index, index=m.movieId)
    users = ratings.userId.astype("category")
    row, col = users.cat.codes.values, ratings.movieId.map(pos).values
    shape = (len(users.cat.categories), len(m))
    centred = ratings.rating - ratings.groupby("userId").rating.transform("mean")
    R = csr_matrix((centred.values, (row, col)), shape=shape)
    B = csr_matrix((np.ones(len(ratings), dtype=np.float32), (row, col)), shape=shape)
    S = cosine_similarity(R.T).astype(np.float32)
    common = (B.T @ B).toarray()
    S *= common / (common + 10)  # kam common users = kam bharosa
    collab = top_k(S)
    # Popularity: weighted rating
    st = ratings.groupby("movieId").rating.agg(["mean", "count"])
    m = m.join(st, on="movieId")
    m["count"] = m["count"].fillna(0)
    v, C = m["count"], ratings.rating.mean()
    wr = (v / (v + min_count)) * m["mean"].fillna(C) + (min_count / (v + min_count)) * C
    m["popularity"] = np.where(v >= min_count, wr, 0)
    return {"movies": m, "tfidf": tfidf, "content": content, "collab": collab}

def scores(art, seeds, method, alpha=0.5):
    if method == "Popularity":
        return art["movies"].popularity.to_numpy(dtype=float)
    def sim(key):
        s = np.asarray(art[key][list(seeds)].sum(axis=0)).ravel()
        return s / len(seeds) if len(seeds) else s
    if method == "Content":
        return sim("content")
    if method == "Collaborative":
        return sim("collab")
    c, f = sim("content"), sim("collab")
    c = c / c.max() if c.max() > 0 else c
    f = f / f.max() if f.max() > 0 else f
    return alpha * c + (1 - alpha) * f

def recommend(art, seeds, method, n=10, exclude=()):
    s = scores(art, seeds, method).copy()
    s[list(set(seeds) | set(exclude))] = 0
    order = np.argsort(-s, kind="stable")[:n]
    return [(int(i), float(s[i])) for i in order if s[i] > 0]
