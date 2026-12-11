# MARBERT 3-Seed Orthographic Normalization Ablation
- `marbert_3seed_ablation.ipynb`: 3-seed MARBERT fine-tuning and evaluation notebook across normalization levels L0–L3 on ArSarcasm-v2.
- `marbert_sentiment_results.csv`: 3-seed sentiment macro-F1, Gulf-subset F1, paired bootstrap CIs, and Holm-corrected p-values.
- `marbert_dialect_gulf_results.csv`: 3-seed Gulf dialect Binary-F1, paired bootstrap CIs, and Holm-corrected p-values.

> **Reproducibility Note:** Run `marbert_3seed_ablation.ipynb` from the repository root in Google Colab so `train_marbert_colab.py`, `benchmark_fertility_f1.py`, and `khaleeji_normalizer.py` are on `PYTHONPATH`, and update `save_dir` to your own Google Drive backup path.

> **Note:** `marbert_3seed_ablation.ipynb` expects the root Python modules (`khaleeji_normalizer.py`, `benchmark_fertility_f1.py`, `train_marbert_colab.py`) in the Colab working directory; update `save_dir` to your own Google Drive path before running.
