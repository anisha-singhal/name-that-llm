# Name That LLM (A1)

Identify which of 18 LLMs wrote a short passage. Kaggle competition: https://www.kaggle.com/competitions/name-that-llm

Team `24bcs10020` (Kaggle user `anisha1506`).

## Layout

| Path | What it is |
|------|------------|
| `experiments/cv.py`, `cv2.py`, `cv3.py` | Early local cross-validation runs (TF-IDF variants) |
| `experiments/build_notebook.py` | Builds the TF-IDF notebook in `kaggle-kernel/` |
| `kaggle-kernel/` | Notebook 1: TF-IDF + style statistics + logistic regression, experiment table and error analysis |
| `kaggle-deberta/` | Notebook 2: fine-tuned DeBERTa-v3-base blended with notebook 1's model |
| `results/` | Kaggle run logs; every number in the report comes from these |

## Validation

5-fold `GroupKFold` on `prompt_id`. Test passages answer prompts that aren't in training, so validation must hold out whole prompts.

## Run

The notebooks are written for Kaggle (competition data plus the `gauripatil2299/deberta-v3-base` model, internet off). To push one:

```bash
python experiments/build_notebook.py kaggle-kernel/notebook.ipynb
kaggle kernels push -p kaggle-kernel
```
