# Builds kaggle-kernel/notebook.ipynb: experiment table, error analysis, then the final submission.
# Every number in REPORT.md must come from this notebook's output.
import json, sys
cells = [
("markdown", """# Name That LLM: which of 18 LLMs wrote this paragraph?

**Approach:** TF-IDF over word and character n-grams, optional hand-made style statistics, and one multinomial logistic regression.

**Validation:** 5-fold `GroupKFold` on `prompt_id`. Test passages answer prompts that are not in `train.csv`, so a passage's prompt must never be in both the training and validation folds. A random split would leak the topic and overstate the score.

**Metric:** balanced accuracy (the mean per-model recall), the same as the leaderboard."""),
("code", """import os, re, time
import numpy as np, pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)

DATA = '/kaggle/input/competitions/name-that-llm'
if not os.path.exists(DATA):
    DATA = '/kaggle/input/name-that-llm'
train = pd.read_csv(f'{DATA}/train.csv')
test = pd.read_csv(f'{DATA}/test.csv')
print('train', train.shape, 'test', test.shape, 'prompts', train.prompt_id.nunique(), 'models', train.model.nunique())
print('words per passage:', train.text.str.split().str.len().describe().round(1).to_dict())"""),
("markdown", "## Features"),
("code", """WORD_LOWER = dict(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
CHAR_LOWER = dict(analyzer='char_wb', ngram_range=(2, 5), sublinear_tf=True, min_df=2, max_features=300000)
# Cased variants keep capitals and punctuation as tokens: em dashes, curly quotes and semicolons differ by lab.
WORD_CASED = dict(ngram_range=(1, 2), sublinear_tf=True, min_df=2, lowercase=False, token_pattern=r"\\w+|[^\\w\\s]")
CHAR_CASED = dict(analyzer='char', ngram_range=(1, 5), sublinear_tf=True, min_df=2, lowercase=False, max_features=400000)

STYLE_NAMES = ['chars', 'log_chars', 'words', 'chars_per_word', 'words_per_sentence', 'em_dash', 'en_dash', 'semicolon',
               'colon', 'comma', 'newlines', 'bold', 'hash', 'bullets', 'straight_dquote', 'curly_dquote',
               'straight_squote', 'curly_squote', 'paren', 'upper_ratio', 'digit_ratio', 'type_token_ratio', 'ends_with_stop']
def style(texts):
    rows = []
    for t in texts:
        w = t.split(); s = [x for x in re.split(r"[.!?]+\\s", t) if x.strip()]; n = max(len(t), 1)
        rows.append([len(t), np.log1p(len(t)), len(w), len(t)/max(len(w),1), len(w)/max(len(s),1),
                     t.count('\\u2014')/n*1e3, t.count('\\u2013')/n*1e3, t.count(';')/n*1e3,
                     t.count(':')/n*1e3, t.count(',')/n*1e3, t.count('\\n'), t.count('**'),
                     t.count('#'), t.count('- '), t.count('"')/n*1e3, t.count('\\u201c')/n*1e3,
                     t.count("'")/n*1e3, t.count('\\u2019')/n*1e3, t.count('(')/n*1e3,
                     sum(c.isupper() for c in t)/n, sum(c.isdigit() for c in t)/n,
                     len(set(x.lower() for x in w))/max(len(w),1), int(t.rstrip()[-1:] in '.!?')])
    return np.array(rows, dtype=float)

def fit_predict(cfg, tr_text, tr_y, te_text):
    A, B = [], []
    for kw in cfg['vecs']:
        v = TfidfVectorizer(**kw); A.append(v.fit_transform(tr_text)); B.append(v.transform(te_text))
    if cfg['style']:
        sc = StandardScaler()
        A.append(csr_matrix(sc.fit_transform(style(tr_text)))); B.append(csr_matrix(sc.transform(style(te_text))))
    m = LogisticRegression(C=cfg['C'], max_iter=3000).fit(hstack(A).tocsr(), tr_y)
    return m.predict(hstack(B).tocsr())

X, y, g = train.text.values, train.model.values, train.prompt_id.values
folds = list(GroupKFold(5).split(X, y, g))
def cv(cfg):
    oof = np.empty(len(y), dtype=object)
    for tri, vai in folds:
        oof[vai] = fit_predict(cfg, X[tri], y[tri], X[vai])
    return oof"""),
("markdown", "## Experiment table\n\nEach row adds one change to the row above it. Same folds for every row."),
("code", """EXPERIMENTS = [
    ('E1 word 1-2 gram, lowercase',            dict(vecs=[WORD_LOWER], style=False, C=10)),
    ('E2 char_wb 2-5 gram, lowercase',         dict(vecs=[CHAR_LOWER], style=False, C=10)),
    ('E3 word + char (E1+E2)',                 dict(vecs=[WORD_LOWER, CHAR_LOWER], style=False, C=10)),
    ('E4 E3 + 23 style statistics',            dict(vecs=[WORD_LOWER, CHAR_LOWER], style=True, C=10)),
    ('E5 cased word+punct, cased char 1-5',    dict(vecs=[WORD_CASED, CHAR_CASED], style=False, C=10)),
    ('E6 E5 + style statistics',               dict(vecs=[WORD_CASED, CHAR_CASED], style=True, C=10)),
    ('E7 E6 with C=30 (less regularisation)',  dict(vecs=[WORD_CASED, CHAR_CASED], style=True, C=30)),
]
rows, oofs = [], {}
for name, cfg in EXPERIMENTS:
    t = time.time(); oof = cv(cfg); oofs[name] = oof
    per_fold = [balanced_accuracy_score(y[v], oof[v]) for _, v in folds]
    rows.append(dict(experiment=name, cv_balanced_acc=round(balanced_accuracy_score(y, oof), 4),
                     fold_std=round(float(np.std(per_fold)), 4), seconds=round(time.time() - t)))
    print(rows[-1], flush=True)
results = pd.DataFrame(rows)
print(results.to_string(index=False))"""),
("markdown", "## Error analysis (best configuration, out-of-fold predictions)"),
("code", """BEST = 'E7 E6 with C=30 (less regularisation)'
oof = oofs[BEST]
print(classification_report(y, oof, digits=3))
LAB = {'gpt': 'OpenAI', 'gemini': 'Google', 'claude': 'Anthropic', 'qwen3.8': 'Qwen', 'glm': 'ZAI', 'kimi': 'Moonshot'}
to_lab = lambda m: next(v for k, v in LAB.items() if m.startswith(k))
y_lab, p_lab = np.array([to_lab(m) for m in y]), np.array([to_lab(m) for m in oof])
print('lab-level balanced accuracy (6 labs):', round(balanced_accuracy_score(y_lab, p_lab), 4))
wrong = oof != y
print('share of errors that stay inside the right lab:', round(float((y_lab[wrong] == p_lab[wrong]).mean()), 4))"""),
("code", """labels = sorted(train.model.unique())
cm = pd.DataFrame(confusion_matrix(y, oof, labels=labels), index=labels, columns=labels)
pairs = [(a, b, cm.loc[a, b]) for a in labels for b in labels if a != b]
print('Most frequent confusions (true -> predicted, count out of ~150):')
for a, b, n in sorted(pairs, key=lambda x: -x[2])[:12]:
    print(f'  {a:>24} -> {b:<24} {n}')"""),
("code", """words = train.text.str.split().str.len()
bins = pd.cut(words, [0, 80, 120, 180, 400], labels=['<=80', '81-120', '121-180', '>180'])
by_len = pd.DataFrame({'bin': bins, 'y': y, 'p': oof}).groupby('bin', observed=True).apply(
    lambda d: pd.Series({'n': len(d), 'balanced_acc': round(balanced_accuracy_score(d.y, d.p), 4)}))
print('Accuracy by passage length (words):'); print(by_len)"""),
("code", """S = pd.DataFrame(style(X), columns=STYLE_NAMES); S['model'] = y
print('Style statistic means per model (per 1000 chars where noted in code):')
print(S.groupby('model')[['words', 'em_dash', 'semicolon', 'colon', 'curly_dquote', 'type_token_ratio']].mean().round(2))"""),
("markdown", "## Final model: E7 trained on all 2,699 passages, then predict the hidden test set"),
("code", """pred = fit_predict(dict(EXPERIMENTS)[BEST], X, y, test.text.values)
sub = pd.DataFrame({'id': test['id'], 'model': pred})
assert sub.id.is_unique and sub.model.notna().all() and len(sub) == len(test) and sub.model.isin(labels).all()
sub.to_parquet('submission.parquet', index=False)
sub.head()"""),
]
nb = {"cells": [{"cell_type": t, "metadata": {}, "source": s, **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in cells],
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(sys.argv[1], "w"), indent=1)
