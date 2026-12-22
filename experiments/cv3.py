# Round 3: wider char n-grams, more regularisation choices, and an SVM on the round-2 best features.
import sys, json, time, importlib.util
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import balanced_accuracy_score
spec = importlib.util.spec_from_file_location("cv2", sys.argv[3]); cv2 = importlib.util.module_from_spec(spec)
sys.argv_saved = sys.argv; sys.argv = ["x", sys.argv[1], "/dev/null"]
src = open(spec.origin).read().split("W0 = dict")[0]  # reuse data loading + style() only
exec(src, cv2.__dict__); sys.argv = sys.argv_saved
X, y, g, style = cv2.X, cv2.y, cv2.g, cv2.style

W1 = dict(ngram_range=(1, 2), sublinear_tf=True, min_df=2, lowercase=False, token_pattern=r"\w+|[^\w\s]")
W13 = dict(W1, ngram_range=(1, 3))
C1 = dict(analyzer="char", ngram_range=(1, 5), sublinear_tf=True, min_df=2, lowercase=False, max_features=400000)
C6 = dict(C1, ngram_range=(1, 6), max_features=800000)

def run(wkw, ckw, clf):
    oof = np.empty(len(y), dtype=object)
    for tri, vai in GroupKFold(5).split(X, y, g):
        wv, cv, sc = TfidfVectorizer(**wkw), TfidfVectorizer(**ckw), StandardScaler()
        A = hstack([wv.fit_transform(X[tri]), cv.fit_transform(X[tri]), csr_matrix(sc.fit_transform(style(X[tri])))]).tocsr()
        B = hstack([wv.transform(X[vai]), cv.transform(X[vai]), csr_matrix(sc.transform(style(X[vai])))]).tocsr()
        oof[vai] = clf().fit(A, y[tri]).predict(B)
    return round(balanced_accuracy_score(y, oof), 4)

configs = {
    "C100": (W1, C1, lambda: LogisticRegression(C=100, max_iter=4000)),
    "svc_C1": (W1, C1, lambda: LinearSVC(C=1)),
    "word13_C30": (W13, C1, lambda: LogisticRegression(C=30, max_iter=4000)),
    "char16_C30": (W1, C6, lambda: LogisticRegression(C=30, max_iter=4000)),
}
res = {}
for name, args in configs.items():
    t = time.time(); res[name] = run(*args); print(name, res[name], f"{time.time()-t:.0f}s", flush=True)
json.dump(res, open(sys.argv[2], "w"), indent=1)
