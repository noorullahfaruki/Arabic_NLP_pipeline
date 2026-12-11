# Arabic_NLP_pipeline

An open-source Arabic text normalization, tokenizer diagnostics, and ablation pipeline for Modern Standard Arabic (MSA) and Gulf (Khaleeji) Arabic NLP.

## Preprint & MARBERT 3-Seed Ablation Study (`experiments/`)

Paper: **When Does Normalization Hurt? An Empirical Ablation of Pre-Tokenization Normalization on Arabic Sentiment Analysis and Gulf Dialect Identification**

| Normalization Level | Sentiment Macro-F1 (3-Seed Mean) | Gulf Dialect Binary-F1 (3-Seed Mean) |
| :--- | :---: | :---: |
| **L0 (Raw)** | 66.27 | **36.00** |
| **L1 (Light)** | **66.71** | 35.04 |
| **L2 (MSA Orthographic)** | 65.94 | 33.36 |
| **L3 (Phonetic)** | 66.10 | 35.07 |

- **Ablation Notebook & Results:** [`experiments/`](./experiments/)
- **Preprint (Zenodo DOI):** [https://doi.org/10.5281/zenodo.25074120](https://doi.org/10.5281/zenodo.25074120)

## Repository Structure

- `khaleeji_normalizer.py`: 4-level (`L0`–`L3`), 13 ablated switches rule-based `KhaleejiNormalizer` and `AblationConfig` (pure Python stdlib).
- `test_normalizer.py`: `pytest` unit test suite covering normalization levels, edge cases, and config guards.
- `benchmark_fertility_f1.py`: ArSarcasm-v2 loader, tokenizer fertility diagnostics (AraBERTv02 & MARBERT), and TF-IDF + Logistic Regression Leave-One-Out ablations.
- `train_marbert_colab.py`: 3-seed `UBC-NLP/MARBERT` fine-tuning, paired bootstrap confidence intervals, and Holm-Bonferroni significance testing.
- `diagnostics_unk.py` & `run_diagnostics.py`: Out-of-vocabulary (`[UNK]`) and pre-tokenization diagnostic scripts.
- `requirements.txt`: Python dependencies for the ablation and diagnostic pipeline.
- [`experiments/`](./experiments/): 3-seed MARBERT Colab notebook (`marbert_3seed_ablation.ipynb`) and final evaluation CSVs.
- `arabic_cleaner.py`: Legacy Phase-1 MSA morphological preprocessing prototype (see below).

## Quickstart (Ablation Pipeline)

```bash
pip install -r requirements.txt
pytest -v test_normalizer.py
```

---

## Legacy Phase-1 Prototype: MSA Morphological Pipeline (`arabic_cleaner.py`)

> **Note:** `arabic_cleaner.py` is an earlier standalone MSA preprocessing prototype and is not imported by the normalization ablation study above. Running it requires the optional `camel-tools` and `emoji` packages in addition to `requirements.txt`.

### Overview
Standard whitespace tokenization struggles on Morphologically Rich Languages (MRLs) like Arabic, where clitics (conjunctions, prepositions, definite articles) attach directly to the stem (e.g., `وبالسيارة`). `arabic_cleaner.py` demonstrates a basic MSA cleaning and morphological segmentation workflow:

1. **Noise Reduction:** Strips non-Arabic alphanumeric characters and foreign punctuation via regex.
2. **Unicode Cleansing:** Removes Unicode emojis using `emoji`.
3. **Morphological Tokenization:** Uses **CAMeL Tools** (`calima-msa-r13` MLE disambiguator with the `d3tok` scheme) to segment clitics from stems.

### Example Output
- **Raw Input:** `مرحبا بك!!! 123 في الورشة 😂`
- **Cleaned & Tokenized Output:** `['مرحبا', 'بك', 'في', 'ال+_ورشة']`
