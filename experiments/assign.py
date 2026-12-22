# Does "one model per prompt" help? Use out-of-fold TF-IDF probabilities, then
# (a) assign labels inside the TRUE prompt groups with the Hungarian algorithm,
# (b) recover the groups by clustering passages on topic words, then assign.
import sys, numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import balanced_accuracy_score, adjusted_rand_score
from scipy.sparse import hstack

tr = pd.read_csv(sys.argv[1]); X, y, g = tr.text.values, tr.model.values, tr.prompt_id.values
labels = sorted(set(y)); yi = np.array([labels.index(m) for m in y])
W = dict(ngram_range=(1, 2), sublinear_tf=True, min_df=2, lowercase=False, token_pattern=r"\w+|[^\w\s]")
C = dict(analyzer="char", ngram_range=(1, 5), sublinear_tf=True, min_df=2, lowercase=False, max_features=400000)
P = np.zeros((len(y), len(labels)))
for tri, vai in GroupKFold(5).split(X, y, g):
    wv, cv = TfidfVectorizer(**W), TfidfVectorizer(**C)
    A = hstack([wv.fit_transform(X[tri]), cv.fit_transform(X[tri])]).tocsr()
    B = hstack([wv.transform(X[vai]), cv.transform(X[vai])]).tocsr()
    P[vai] = LogisticRegression(C=10, max_iter=3000).fit(A, yi[tri]).predict_proba(B)
print("argmax:", round(balanced_accuracy_score(yi, P.argmax(1)), 4))

def assign(P, groups):
    pred = P.argmax(1).copy()
    for gid in np.unique(groups):
        idx = np.where(groups == gid)[0]
        if len(idx) > P.shape[1]:
            continue  # shortcut: oversized cluster keeps argmax; splitting it would need a second pass
        r, c = linear_sum_assignment(-np.log(P[idx] + 1e-9))
        pred[idx[r]] = c
    return pred
print("hungarian, true prompts:", round(balanced_accuracy_score(yi, assign(P, g)), 4))

# Topic clustering: lowercase content words only, so style does not drive the grouping.
topic = TfidfVectorizer(lowercase=True, stop_words="english", sublinear_tf=True, min_df=1).fit_transform(X)
for thr in (0.6, 0.7, 0.8, 0.9):
    cl = AgglomerativeClustering(n_clusters=None, distance_threshold=thr, metric="cosine", linkage="average").fit_predict(topic.toarray())
    sizes = np.bincount(cl)
    print(f"thr {thr}: clusters {cl.max()+1}, ARI vs prompt {adjusted_rand_score(g, cl):.3f}, >18: {(sizes>18).sum()}, "
          f"hungarian bal acc {balanced_accuracy_score(yi, assign(P, cl)):.4f}")

def cluster(topic_dense, thr, cap=18):
    cl = AgglomerativeClustering(n_clusters=None, distance_threshold=thr, metric="cosine", linkage="average").fit_predict(topic_dense)
    nxt = cl.max() + 1
    for c in np.unique(cl):
        idx = np.where(cl == c)[0]
        if len(idx) > cap:  # split an oversized group into the fewest pieces of <= cap
            k = int(np.ceil(len(idx) / cap))
            sub = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(topic_dense[idx])
            for s in range(1, k):
                cl[idx[sub == s]] = nxt; nxt += 1
    return cl
Td = topic.toarray()
print("--- with oversized-group splitting")
for thr in (0.85, 0.88, 0.9, 0.92, 0.94, 0.96):
    cl = cluster(Td, thr)
    print(f"thr {thr}: clusters {cl.max()+1}, ARI {adjusted_rand_score(g, cl):.3f}, max size {np.bincount(cl).max()}, "
          f"hungarian bal acc {balanced_accuracy_score(yi, assign(P, cl)):.4f}")
