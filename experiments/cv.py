# GroupKFold by prompt_id: the same prompt appears under several models, so random splits would leak.
import sys, json, time
import pandas as pd, numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline, make_union
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import balanced_accuracy_score

tr = pd.read_csv(sys.argv[1])
X, y, g = tr.text.values, tr.model.values, tr.prompt_id.values
word = lambda: TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
char = lambda: TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2, max_features=300000)
configs = {
    "word_lr": lambda: make_pipeline(word(), LogisticRegression(C=10, max_iter=2000)),
    "char_lr": lambda: make_pipeline(char(), LogisticRegression(C=10, max_iter=2000)),
    "word+char_lr": lambda: make_pipeline(make_union(word(), char()), LogisticRegression(C=10, max_iter=2000)),
    "word+char_svc": lambda: make_pipeline(make_union(word(), char()), LinearSVC(C=0.5)),
}
res = {}
for name, mk in configs.items():
    t = time.time(); oof = np.empty(len(y), dtype=object)
    for tri, vai in GroupKFold(5).split(X, y, g):
        oof[vai] = mk().fit(X[tri], y[tri]).predict(X[vai])
    res[name] = round(balanced_accuracy_score(y, oof), 4)
    print(name, res[name], f"{time.time()-t:.0f}s", flush=True)
json.dump(res, open(sys.argv[2], "w"), indent=1)
