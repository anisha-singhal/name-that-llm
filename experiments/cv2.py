# Round 2: keep case and punctuation (style signals), add simple style statistics.
import sys, json, time, re
import pandas as pd, numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

tr = pd.read_csv(sys.argv[1])
X, y, g = tr.text.values, tr.model.values, tr.prompt_id.values

def style(texts):
    rows = []
    for t in texts:
        w = t.split(); s = [x for x in re.split(r"[.!?]+\s", t) if x.strip()]
        rows.append([len(t), np.log1p(len(t)), len(w), len(t)/max(len(w),1), len(w)/max(len(s),1),
                     t.count("\u2014")/len(t)*1e3, t.count("\u2013")/len(t)*1e3, t.count(";")/len(t)*1e3,
                     t.count(":")/len(t)*1e3, t.count(",")/len(t)*1e3, t.count("\n"), t.count("**"),
                     t.count("#"), t.count("- "), t.count('"')/len(t)*1e3, t.count("\u201c")/len(t)*1e3,
                     t.count("'")/len(t)*1e3, t.count("\u2019")/len(t)*1e3, t.count("(")/len(t)*1e3,
                     sum(c.isupper() for c in t)/len(t), sum(c.isdigit() for c in t)/len(t),
                     len(set(x.lower() for x in w))/max(len(w),1), int(t.rstrip()[-1:] in ".!?")])
    return np.array(rows, dtype=float)

def run(word_kw, char_kw, use_style, C=10):
    oof = np.empty(len(y), dtype=object)
    for tri, vai in GroupKFold(5).split(X, y, g):
        wv, cv = TfidfVectorizer(**word_kw), TfidfVectorizer(**char_kw)
        parts_tr = [wv.fit_transform(X[tri]), cv.fit_transform(X[tri])]
        parts_va = [wv.transform(X[vai]), cv.transform(X[vai])]
        if use_style:
            sc = StandardScaler(); parts_tr.append(csr_matrix(sc.fit_transform(style(X[tri]))))
            parts_va.append(csr_matrix(sc.transform(style(X[vai]))))
        m = LogisticRegression(C=C, max_iter=3000).fit(hstack(parts_tr).tocsr(), y[tri])
        oof[vai] = m.predict(hstack(parts_va).tocsr())
    return round(balanced_accuracy_score(y, oof), 4)

W0 = dict(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
C0 = dict(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2, max_features=300000)
W1 = dict(ngram_range=(1, 2), sublinear_tf=True, min_df=2, lowercase=False, token_pattern=r"\w+|[^\w\s]")
C1 = dict(analyzer="char", ngram_range=(1, 5), sublinear_tf=True, min_df=2, lowercase=False, max_features=400000)
configs = {"baseline_again": (W0, C0, False), "baseline+style": (W0, C0, True),
           "cased_punct": (W1, C1, False), "cased_punct+style": (W1, C1, True),
           "cased_punct+style_C30": (W1, C1, True, 30)}
res = {}
for name, args in configs.items():
    t = time.time(); res[name] = run(*args); print(name, res[name], f"{time.time()-t:.0f}s", flush=True)
json.dump(res, open(sys.argv[2], "w"), indent=1)
