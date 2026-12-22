# Soft alternative to hard one-per-prompt assignment: rescale class probabilities so no model is over-predicted.
import sys, numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from scipy.sparse import hstack
tr = pd.read_csv(sys.argv[1]); X, y, g = tr.text.values, tr.model.values, tr.prompt_id.values
labels = sorted(set(y)); yi = np.array([labels.index(m) for m in y])
W = dict(ngram_range=(1, 2), sublinear_tf=True, min_df=2, lowercase=False, token_pattern=r"\w+|[^\w\s]")
C = dict(analyzer="char", ngram_range=(1, 5), sublinear_tf=True, min_df=2, lowercase=False, max_features=400000)
P = np.zeros((len(y), 18))
for tri, vai in GroupKFold(5).split(X, y, g):
    a, b = TfidfVectorizer(**W), TfidfVectorizer(**C)
    A = hstack([a.fit_transform(X[tri]), b.fit_transform(X[tri])]).tocsr(); B = hstack([a.transform(X[vai]), b.transform(X[vai])]).tocsr()
    P[vai] = LogisticRegression(C=10, max_iter=3000).fit(A, yi[tri]).predict_proba(B)

def balance(P, iters=50, power=1.0):
    # Sinkhorn: alternately normalise rows to 1 and columns to n/K, so every model gets the same total probability.
    Q = P ** power
    for _ in range(iters):
        Q = Q / Q.sum(0, keepdims=True) * (len(Q) / Q.shape[1])
        Q = Q / Q.sum(1, keepdims=True)
    return Q
ba = lambda yy, p: round(balanced_accuracy_score(yy, p), 4)
print("argmax:", ba(yi, P.argmax(1)), "| balanced:", ba(yi, balance(P).argmax(1)), "| pred counts max/min:",
      np.bincount(P.argmax(1), minlength=18).max(), np.bincount(P.argmax(1), minlength=18).min(), "->",
      np.bincount(balance(P).argmax(1), minlength=18).max(), np.bincount(balance(P).argmax(1), minlength=18).min())
# Unequal test mix: drop a random 0-70% of each model's passages, as the hidden test may do.
rng = np.random.default_rng(0)
for trial in range(3):
    keep = np.concatenate([rng.choice(np.where(yi == k)[0], int(150 * rng.uniform(0.3, 1.0)), replace=False) for k in range(18)])
    print(f"unequal mix {trial}: n={len(keep)} argmax {ba(yi[keep], P[keep].argmax(1))} balanced {ba(yi[keep], balance(P[keep]).argmax(1))}")

import json
nb = json.load(open(sys.argv[2])); src = next(c["source"] for c in nb["cells"] if "def topic_groups" in c["source"]).split("if not SCORING:")[0]
exec(src)
for trial in range(3):
    keep = np.sort(np.concatenate([rng.choice(np.where(yi == k)[0], int(150 * rng.uniform(0.3, 1.0)), replace=False) for k in range(18)]))
    grp = topic_groups(X[keep])
    print(f"unequal mix {trial}: argmax {ba(yi[keep], P[keep].argmax(1))} | assign topic {ba(yi[keep], assign(P[keep], grp))} | assign true {ba(yi[keep], assign(P[keep], g[keep]))} | groups {len(np.unique(grp))}")
# What if prompts repeat across models more than once (e.g. 2 samples per model per prompt)? Merge prompt pairs.
g2 = np.array([f"pair{int(p[1:]) // 2}" for p in g])
print("2 answers per model per group (true pairs):", ba(yi, assign(P, g2)))
