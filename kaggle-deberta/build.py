# Builds notebook.ipynb: DeBERTa-v3-base fine-tune + TF-IDF LR, blended on out-of-fold probabilities.
import json, sys
cells = [
("markdown", """# Name That LLM v2: fine-tuned DeBERTa-v3-base + TF-IDF logistic regression

The TF-IDF model (v1, public LB 0.333) only sees surface n-grams. A pretrained transformer can learn phrasing and rhythm beyond fixed n-grams.

**Plan:** 5-fold `GroupKFold` on `prompt_id` (same folds for both models). Get out-of-fold class probabilities from each model, pick the blend weight on those, then train both on all data and predict test.

When Kaggle reruns this notebook on the hidden test set (`len(test) > 3`), the cross-validation part is skipped to save GPU time. Only the final fit runs."""),
("code", """import os, re, glob, time, random, math
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_cosine_schedule_with_warmup
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)

DATA = '/kaggle/input/competitions/name-that-llm'
if not os.path.exists(DATA):
    DATA = '/kaggle/input/name-that-llm'
MODEL_DIR = os.path.dirname(glob.glob('/kaggle/input/**/deberta-v3-base/config.json', recursive=True)[0])
train = pd.read_csv(f'{DATA}/train.csv'); test = pd.read_csv(f'{DATA}/test.csv')
SCORING = len(test) > 3  # hidden-test rerun: skip CV
LABELS = sorted(train.model.unique()); L2I = {m: i for i, m in enumerate(LABELS)}
X, y, g = train.text.values, train.model.values, train.prompt_id.values
yi = np.array([L2I[m] for m in y])
folds = list(GroupKFold(5).split(X, y, g))
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(MODEL_DIR, DEVICE, torch.cuda.get_device_name(0) if DEVICE == 'cuda' else '', 'scoring run:', SCORING)"""),
("markdown", "## Model A: TF-IDF + style statistics + logistic regression (v1 best, experiment E7)"),
("code", """WORD = dict(ngram_range=(1, 2), sublinear_tf=True, min_df=2, lowercase=False, token_pattern=r"\\w+|[^\\w\\s]")
CHAR = dict(analyzer='char', ngram_range=(1, 5), sublinear_tf=True, min_df=2, lowercase=False, max_features=400000)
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
def tfidf_proba(tr_text, tr_y, te_text):
    wv, cv, sc = TfidfVectorizer(**WORD), TfidfVectorizer(**CHAR), StandardScaler()
    A = hstack([wv.fit_transform(tr_text), cv.fit_transform(tr_text), csr_matrix(sc.fit_transform(style(tr_text)))]).tocsr()
    B = hstack([wv.transform(te_text), cv.transform(te_text), csr_matrix(sc.transform(style(te_text)))]).tocsr()
    m = LogisticRegression(C=30, max_iter=3000).fit(A, tr_y)
    assert list(m.classes_) == list(range(len(LABELS)))
    return m.predict_proba(B)"""),
("markdown", "## Model B: DeBERTa-v3-base fine-tuned for 18-way classification"),
("code", """MAX_LEN, BS, EPOCHS, LR, SEED = 384, 16, 5, 3e-5, 42
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
lens = [len(tok(t)['input_ids']) for t in X[:500]]
print('tokens per passage (first 500): max', max(lens), 'p95', int(np.percentile(lens, 95)))

def batches(texts, labels=None, shuffle=False):
    idx = list(range(len(texts)))
    def collate(b):
        enc = tok([texts[i] for i in b], truncation=True, max_length=MAX_LEN, padding=True, return_tensors='pt')
        if labels is not None: enc['labels'] = torch.tensor([labels[i] for i in b])
        return enc
    return DataLoader(idx, batch_size=BS if labels is not None else 64, shuffle=shuffle, collate_fn=collate)

def deberta_proba(tr_text, tr_y, te_text):
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, num_labels=len(LABELS), torch_dtype=torch.float32).to(DEVICE)  # the Kaggle copy is stored in fp16
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    dl = batches(list(tr_text), list(tr_y), shuffle=True)
    sched = get_cosine_schedule_with_warmup(opt, int(0.1 * EPOCHS * len(dl)), EPOCHS * len(dl))
    scaler = torch.cuda.amp.GradScaler()
    model.train()
    for ep in range(EPOCHS):
        t, tot = time.time(), 0.0
        for b in dl:
            b = {k: v.to(DEVICE) for k, v in b.items()}
            with torch.autocast('cuda', dtype=torch.float16):
                loss = model(**b).loss
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        print(f'  epoch {ep}: loss {tot/len(dl):.4f} ({time.time()-t:.0f}s)', flush=True)
    model.eval(); out = []
    with torch.no_grad():
        for b in batches(list(te_text)):
            b = {k: v.to(DEVICE) for k, v in b.items()}
            with torch.autocast('cuda', dtype=torch.float16):
                out.append(torch.softmax(model(**b).logits.float(), -1).cpu().numpy())
    del model; torch.cuda.empty_cache()
    return np.concatenate(out)"""),
("markdown", "## Cross-validation: out-of-fold probabilities for both models (same folds)"),
("code", """if not SCORING:
    oof_t = np.zeros((len(X), len(LABELS))); oof_d = np.zeros((len(X), len(LABELS)))
    for f, (tri, vai) in enumerate(folds):
        t = time.time()
        oof_t[vai] = tfidf_proba(X[tri], yi[tri], X[vai])
        oof_d[vai] = deberta_proba(X[tri], yi[tri], X[vai])
        print(f'fold {f}: tfidf {balanced_accuracy_score(yi[vai], oof_t[vai].argmax(1)):.4f}  '
              f'deberta {balanced_accuracy_score(yi[vai], oof_d[vai].argmax(1)):.4f}  ({time.time()-t:.0f}s)', flush=True)
    rows = []
    for w in np.round(np.arange(0, 1.01, 0.1), 1):
        p = (w * oof_d + (1 - w) * oof_t).argmax(1)
        rows.append(dict(deberta_weight=w, cv_balanced_acc=round(balanced_accuracy_score(yi, p), 4)))
    blend = pd.DataFrame(rows); print(blend.to_string(index=False))
    W = float(blend.loc[blend.cv_balanced_acc.idxmax(), 'deberta_weight'])
    print('chosen DeBERTa weight:', W)
else:
    W = 0.7  # shortcut: hard-coded from the CV run of this notebook version; rerun CV when the model changes"""),
("markdown", "## Error analysis of the blend (out-of-fold)"),
("code", """if not SCORING:
    pred = np.array(LABELS)[(W * oof_d + (1 - W) * oof_t).argmax(1)]
    print('blend CV balanced accuracy:', round(balanced_accuracy_score(y, pred), 4))
    print(classification_report(y, pred, digits=3))
    LAB = {'gpt': 'OpenAI', 'gemini': 'Google', 'claude': 'Anthropic', 'qwen3.8': 'Qwen', 'glm': 'ZAI', 'kimi': 'Moonshot'}
    to_lab = lambda m: next(v for k, v in LAB.items() if m.startswith(k))
    yl, pl = np.array([to_lab(m) for m in y]), np.array([to_lab(m) for m in pred])
    print('lab-level balanced accuracy (6 labs):', round(balanced_accuracy_score(yl, pl), 4))
    print('share of errors inside the right lab:', round(float((yl[pred != y] == pl[pred != y]).mean()), 4))
    cm = pd.DataFrame(confusion_matrix(y, pred, labels=LABELS), index=LABELS, columns=LABELS)
    pairs = sorted([(a, b, cm.loc[a, b]) for a in LABELS for b in LABELS if a != b], key=lambda x: -x[2])[:12]
    print('Most frequent confusions (true -> predicted):')
    for a, b, n in pairs: print(f'  {a:>24} -> {b:<24} {n}')
    words = train.text.str.split().str.len()
    bins = pd.cut(words, [0, 80, 120, 180, 400], labels=['<=80', '81-120', '121-180', '>180'])
    for b in bins.cat.categories:
        mk = (bins == b).values
        print(f'length {b:>8} words: n={mk.sum():4d}  balanced acc {balanced_accuracy_score(y[mk], pred[mk]):.4f}')"""),
("markdown", "## Final fit on all 2,699 passages and prediction"),
("code", """p = W * deberta_proba(X, yi, test.text.values) + (1 - W) * tfidf_proba(X, yi, test.text.values)
sub = pd.DataFrame({'id': test['id'], 'model': np.array(LABELS)[p.argmax(1)]})
assert sub.id.is_unique and sub.model.notna().all() and len(sub) == len(test) and sub.model.isin(LABELS).all()
sub.to_parquet('submission.parquet', index=False)
sub.head()"""),
]
nb = {"cells": [{"cell_type": t, "metadata": {}, "source": s, **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in cells],
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(sys.argv[1], "w"), indent=1)
