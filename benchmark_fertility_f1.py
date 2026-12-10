"""
benchmark_fertility_f1.py
End-to-End Empirical Evaluation Pipeline for Khaleeji Arabic Normalization.
- Vectorized NumPy bootstrap (n_boot=10000 runs in seconds instead of 60 minutes).
- Explicit download verification and positive Gulf sample assertions.
- Per-metric Holm-Bonferroni step-down correction and '< 0.001' p-value formatting.
Run via: python benchmark_fertility_f1.py
"""

import os
import urllib.request
from dataclasses import replace
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion

from khaleeji_normalizer import KhaleejiNormalizer

ARSARCASM_URLS = [
    (
        "https://raw.githubusercontent.com/iabufarha/ArSarcasm-v2/main/ArSarcasm-v2/training_data.csv",
        "https://raw.githubusercontent.com/iabufarha/ArSarcasm-v2/main/ArSarcasm-v2/testing_data.csv",
    ),
    (
        "https://raw.githubusercontent.com/iabufarha/ArSarcasm-v2/main/training_data.csv",
        "https://raw.githubusercontent.com/iabufarha/ArSarcasm-v2/main/testing_data.csv",
    ),
    (
        "https://raw.githubusercontent.com/iabufarha/ArSarcasm-v2/master/ArSarcasm-v2/training_data.csv",
        "https://raw.githubusercontent.com/iabufarha/ArSarcasm-v2/master/ArSarcasm-v2/testing_data.csv",
    ),
    (
        "https://raw.githubusercontent.com/iabufarha/ArSarcasm-v2/master/training_data.csv",
        "https://raw.githubusercontent.com/iabufarha/ArSarcasm-v2/master/testing_data.csv",
    ),
]


def holm(p: List[float]) -> np.ndarray:
    """Holm-Bonferroni step-down multiple-testing correction (applied per metric family)."""
    p_arr = np.asarray(p, dtype=float)
    order = np.argsort(p_arr)
    m = len(p_arr)
    adj = np.empty(m, dtype=float)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p_arr[i])
        adj[i] = min(1.0, run)
    return np.round(adj, 4)


def fmt_p(p_val: float) -> str:
    """Formats p-values so 0.0 is reported as '< 0.001'."""
    return "< 0.001" if p_val < 0.001 else f"{p_val:.4f}"


def load_arsarcasm_v2(data_dir: str = "data") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Downloads ArSarcasm-v2, raises clear error on failure, and verifies gold test labels."""
    os.makedirs(data_dir, exist_ok=True)
    train_path = os.path.join(data_dir, "arsarcasm_v2_train.csv")
    test_path = os.path.join(data_dir, "arsarcasm_v2_test.csv")

    if not (os.path.exists(train_path) and os.path.exists(test_path)):
        last_err = None
        for tr_url, te_url in ARSARCASM_URLS:
            try:
                urllib.request.urlretrieve(tr_url, train_path)
                urllib.request.urlretrieve(te_url, test_path)
                break
            except Exception as e:
                last_err = e
        if not (os.path.exists(train_path) and os.path.exists(test_path)):
            raise RuntimeError(
                f"Failed to download ArSarcasm-v2 CSVs from GitHub. Check internet or place "
                f"files manually at {train_path} and {test_path}. Last error: {last_err}"
            )

    df_tr = pd.read_csv(train_path)
    df_te = pd.read_csv(test_path)
    df_tr.columns = [c.strip().lower() for c in df_tr.columns]
    df_te.columns = [c.strip().lower() for c in df_te.columns]

    if "sentiment" not in df_te.columns or df_te["sentiment"].isna().all():
        print("[Notice] Test CSV missing sentiment labels; creating stratified 80/20 split.")
        df_full = df_tr.dropna(subset=["tweet", "sentiment", "dialect"]).copy()
        strat_key = df_full["dialect"].astype(str) + "_" + df_full["sentiment"].astype(str)
        df_tr, df_te = train_test_split(
            df_full, test_size=0.20, random_state=42, stratify=strat_key
        )
    else:
        df_tr = df_tr.dropna(subset=["tweet", "sentiment", "dialect"]).copy()
        df_te = df_te.dropna(subset=["tweet", "sentiment", "dialect"]).copy()

    return df_tr.reset_index(drop=True), df_te.reset_index(drop=True)


def encode_labels_safely(
    s_train: pd.Series, s_test: pd.Series
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Dynamically builds label map from data and guards against NaN values."""
    tr_clean = s_train.astype(str).str.strip().str.lower()
    te_clean = s_test.astype(str).str.strip().str.lower()
    label_map = {label: idx for idx, label in enumerate(sorted(tr_clean.unique()))}
    y_tr = tr_clean.map(label_map).to_numpy()
    y_te = te_clean.map(label_map).to_numpy()
    assert not np.isnan(y_tr.astype(float)).any(), f"NaN in train labels! Map: {label_map}"
    assert not np.isnan(y_te.astype(float)).any(), f"NaN in test labels! Map: {label_map}"
    return y_tr.astype(int), y_te.astype(int), label_map


def fit_predict_tfidf(
    train_x: List[str], train_y: np.ndarray, test_x: List[str]
) -> np.ndarray:
    """Whitespace-tokenized Word (1-2) + Char_wb (2-5) TF-IDF + LogisticRegression."""
    vec = FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                tokenizer=str.split,
                token_pattern=None,
                lowercase=False,
                ngram_range=(1, 2),
                max_features=25000,
                sublinear_tf=True,
            ),
        ),
        (
            "char",
            TfidfVectorizer(
                analyzer="char_wb",
                lowercase=False,
                ngram_range=(2, 5),
                max_features=35000,
                sublinear_tf=True,
            ),
        ),
    ])
    X_tr = vec.fit_transform(train_x)
    X_te = vec.transform(test_x)

    clf = LogisticRegression(
        C=1.0, max_iter=1000, class_weight="balanced", solver="lbfgs", random_state=42
    )
    clf.fit(X_tr, train_y)
    return clf.predict(X_te)


def _vectorized_f1_from_indicators(
    y_true: np.ndarray, preds: np.ndarray, classes: np.ndarray, idx_chunk: np.ndarray
) -> np.ndarray:
    """Computes exact Macro-F1 (or single-class F1) across a batch of bootstrap indices."""
    n_boot_chunk = idx_chunk.shape[0]
    f1_accum = np.zeros(n_boot_chunk, dtype=float)
    for c in classes:
        tp_ind = ((y_true == c) & (preds == c)).astype(np.float32)
        denom_ind = ((y_true == c).astype(np.float32) + (preds == c).astype(np.float32))
        tp_sum = tp_ind[idx_chunk].sum(axis=1)
        denom_sum = denom_ind[idx_chunk].sum(axis=1)
        f1_c = np.divide(2.0 * tp_sum, denom_sum, out=np.zeros_like(tp_sum), where=denom_sum > 0)
        f1_accum += f1_c
    return (f1_accum / len(classes)) * 100.0


def bootstrap_compare(
    y_true: np.ndarray,
    preds_ref: np.ndarray,
    preds_sys: np.ndarray,
    metric_mode: str = "macro",
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Fast vectorized paired bootstrap (n_boot=10000): computes 95% CI for preds_sys,
    delta (sys - ref), 95% CI of delta, and two-sided paired bootstrap p-value.
    """
    n = len(y_true)
    assert n > 0, "Empty evaluation array passed to bootstrap_compare!"

    if metric_mode == "binary_pos1":
        classes = np.array([1])
        obs_ref = f1_score(y_true, preds_ref, pos_label=1, average="binary", zero_division=0) * 100.0
        obs_sys = f1_score(y_true, preds_sys, pos_label=1, average="binary", zero_division=0) * 100.0
    else:
        classes = np.unique(y_true)
        obs_ref = f1_score(y_true, preds_ref, average="macro", zero_division=0) * 100.0
        obs_sys = f1_score(y_true, preds_sys, average="macro", zero_division=0) * 100.0

    obs_diff = obs_sys - obs_ref
    rng = np.random.default_rng(seed)
    boot_sys = np.empty(n_boot, dtype=float)
    boot_diff = np.empty(n_boot, dtype=float)

    chunk_size = 1000
    for start in range(0, n_boot, chunk_size):
        end = min(start + chunk_size, n_boot)
        idx_chunk = rng.integers(0, n, size=(end - start, n))
        f_ref = _vectorized_f1_from_indicators(y_true, preds_ref, classes, idx_chunk)
        f_sys = _vectorized_f1_from_indicators(y_true, preds_sys, classes, idx_chunk)
        boot_sys[start:end] = f_sys
        boot_diff[start:end] = f_sys - f_ref

    centered_diffs = boot_diff - np.mean(boot_diff)
    p_two_sided = float(np.mean(np.abs(centered_diffs) >= np.abs(obs_diff)))

    return {
        "score": round(obs_sys, 2),
        "ci_low": round(float(np.percentile(boot_sys, 2.5)), 2),
        "ci_high": round(float(np.percentile(boot_sys, 97.5)), 2),
        "diff": round(obs_diff, 2),
        "diff_ci_low": round(float(np.percentile(boot_diff, 2.5)), 2),
        "diff_ci_high": round(float(np.percentile(boot_diff, 97.5)), 2),
        "p_raw": round(p_two_sided, 4),
    }


def evaluate_unconfounded_fertility(
    raw_texts: List[str], normalizer: KhaleejiNormalizer, model_names: List[str]
) -> List[Dict[str, Any]]:
    """Computes Subword Fertility & [UNK]% on a fixed URL-stripped word denominator."""
    from transformers import AutoTokenizer

    base_texts = [
        normalizer.re_whitespace.sub(" ", normalizer.re_urls_mentions.sub(" ", t)).strip()
        for t in raw_texts
    ]
    fixed_word_count = sum(len(t.split()) for t in base_texts if t)

    rows: List[Dict[str, Any]] = []
    for mname in model_names:
        tok = AutoTokenizer.from_pretrained(mname)
        unk_id = tok.unk_token_id
        for lvl in [0, 1, 2, 3]:
            cfg = replace(normalizer.get_level_config(lvl), strip_urls_and_mentions=False)
            norm_docs = [normalizer.normalize_with_config(t, cfg) for t in base_texts]
            total_subwords = 0
            total_unks = 0
            for d in norm_docs:
                if not d:
                    continue
                ids = tok.encode(d, add_special_tokens=False)
                total_subwords += len(ids)
                if unk_id is not None:
                    total_unks += sum(1 for i in ids if i == unk_id)
            rows.append({
                "tokenizer": mname,
                "level": lvl,
                "base_words": fixed_word_count,
                "total_subwords": total_subwords,
                "fertility": round(total_subwords / max(1, fixed_word_count), 4),
                "unk_rate_pct": round(100.0 * total_unks / max(1, total_subwords), 4),
            })
    return rows


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    normalizer = KhaleejiNormalizer()

    df_train, df_test = load_arsarcasm_v2()
    print("=" * 92)
    print("1. DATASET SCHEMA & DISTRIBUTION AUDIT:")
    print("Train Columns:", df_train.columns.tolist())
    print("Test Columns :", df_test.columns.tolist())
    print("\nTrain Sentiment Counts:\n", df_train["sentiment"].value_counts())
    print("\nTrain Dialect Counts:\n", df_train["dialect"].value_counts())
    print("\nTest Dialect Counts:\n", df_test["dialect"].value_counts())
    print("=" * 92)

    raw_train = df_train["tweet"].astype(str).tolist()
    raw_test = df_test["tweet"].astype(str).tolist()

    y_sent_tr, y_sent_te, sent_label_map = encode_labels_safely(
        df_train["sentiment"], df_test["sentiment"]
    )
    inv_sent_map = {v: k for k, v in sent_label_map.items()}

    y_gulf_tr = (df_train["dialect"].astype(str).str.strip().str.lower() == "gulf").astype(int).to_numpy()
    y_gulf_te = (df_test["dialect"].astype(str).str.strip().str.lower() == "gulf").astype(int).to_numpy()
    assert y_gulf_tr.sum() > 0 and y_gulf_te.sum() > 0, (
        f"No Gulf tweets found! Train Gulf={y_gulf_tr.sum()}, Test Gulf={y_gulf_te.sum()}"
    )
    gulf_mask_te = y_gulf_te == 1

    sent_preds_lvl: Dict[int, np.ndarray] = {}
    gulf_preds_lvl: Dict[int, np.ndarray] = {}
    vocab_by_lvl: Dict[int, Dict[str, Any]] = {}

    for lvl in [0, 1, 2, 3]:
        cfg = normalizer.get_level_config(lvl)
        tr_norm = [normalizer.normalize_with_config(t, cfg) for t in raw_train]
        te_norm = [normalizer.normalize_with_config(t, cfg) for t in raw_test]

        vocab_by_lvl[lvl] = normalizer.compute_vocab_merges(raw_train, level=lvl)
        sent_preds_lvl[lvl] = fit_predict_tfidf(tr_norm, y_sent_tr, te_norm)
        gulf_preds_lvl[lvl] = fit_predict_tfidf(tr_norm, y_gulf_tr, te_norm)

    # Compute adjacent (L1vL0, L2vL1, L3vL2) AND end-to-end (L3vL0) comparisons + per-metric Holm
    comparisons = [(0, 0), (1, 0), (2, 1), (3, 2), (3, 0)]
    comp_rows: List[Dict[str, Any]] = []

    for sys_lvl, ref_lvl in comparisons:
        s_all = bootstrap_compare(y_sent_te, sent_preds_lvl[ref_lvl], sent_preds_lvl[sys_lvl], "macro")
        s_gulf = bootstrap_compare(
            y_sent_te[gulf_mask_te],
            sent_preds_lvl[ref_lvl][gulf_mask_te],
            sent_preds_lvl[sys_lvl][gulf_mask_te],
            "macro",
        )
        d_gulf = bootstrap_compare(
            y_gulf_te, gulf_preds_lvl[ref_lvl], gulf_preds_lvl[sys_lvl], "binary_pos1"
        )
        tn, fp, fn, tp = confusion_matrix(
            y_gulf_te, gulf_preds_lvl[sys_lvl], labels=[0, 1]
        ).ravel()

        comp_rows.append({
            "comparison": f"L{sys_lvl}_vs_L{ref_lvl}",
            "level": sys_lvl,
            "ref_level": ref_lvl,
            "norm_vocab": vocab_by_lvl[sys_lvl]["norm_vocab_size"],
            "harmless_merges": vocab_by_lvl[sys_lvl]["harmless_merge_groups"],
            "level2_3_merges_proxy": vocab_by_lvl[sys_lvl]["ambiguous_merge_groups"],
            "sent_all_f1": s_all["score"],
            "sent_all_ci_low": s_all["ci_low"],
            "sent_all_ci_high": s_all["ci_high"],
            "sent_all_diff": s_all["diff"],
            "sent_all_p_raw": s_all["p_raw"],
            "sent_gulf_f1": s_gulf["score"],
            "sent_gulf_ci_low": s_gulf["ci_low"],
            "sent_gulf_ci_high": s_gulf["ci_high"],
            "sent_gulf_diff": s_gulf["diff"],
            "sent_gulf_p_raw": s_gulf["p_raw"],
            "gulf_cls_f1": d_gulf["score"],
            "gulf_cls_ci_low": d_gulf["ci_low"],
            "gulf_cls_ci_high": d_gulf["ci_high"],
            "gulf_cls_diff": d_gulf["diff"],
            "gulf_cls_p_raw": d_gulf["p_raw"],
            "gulf_tp": int(tp),
            "gulf_fp": int(fp),
            "gulf_fn": int(fn),
            "gulf_tn": int(tn),
        })

    df_levels = pd.DataFrame(comp_rows)
    for col in ["sent_all_p_raw", "sent_gulf_p_raw", "gulf_cls_p_raw"]:
        holm_col = col.replace("_p_raw", "_p_holm")
        df_levels[holm_col] = 1.0
        df_levels.loc[1:, holm_col] = holm(df_levels.loc[1:, col].tolist())
        df_levels[holm_col + "_str"] = df_levels[holm_col].map(fmt_p)

    df_levels.to_csv("results/level_metrics.csv", index=False)
    print("\n2. MAIN 4-LEVEL & END-TO-END RESULTS (PER-METRIC HOLM CORRECTION, N_BOOT=10000):")
    print(df_levels[[
        "comparison", "norm_vocab", "level2_3_merges_proxy", "sent_all_f1", "sent_all_diff",
        "sent_all_p_holm_str", "sent_gulf_f1", "gulf_cls_f1", "gulf_cls_diff", "gulf_cls_p_holm_str"
    ]].to_string(index=False))

    # Export Error Analysis CSV with explicit L1_correct and L3_correct flags
    err_rows = []
    for idx in np.where(gulf_mask_te)[0]:
        s_l1_ok = bool(sent_preds_lvl[1][idx] == y_sent_te[idx])
        s_l3_ok = bool(sent_preds_lvl[3][idx] == y_sent_te[idx])
        g_l1_ok = bool(gulf_preds_lvl[1][idx] == y_gulf_te[idx])
        g_l3_ok = bool(gulf_preds_lvl[3][idx] == y_gulf_te[idx])

        if (s_l1_ok != s_l3_ok) or (g_l1_ok != g_l3_ok):
            err_rows.append({
                "test_idx": int(idx),
                "raw_tweet": raw_test[idx],
                "level1_text": normalizer.normalize(raw_test[idx], level=1),
                "level3_text": normalizer.normalize(raw_test[idx], level=3),
                "gold_sentiment": inv_sent_map[int(y_sent_te[idx])],
                "pred_sent_L1": inv_sent_map[int(sent_preds_lvl[1][idx])],
                "pred_sent_L3": inv_sent_map[int(sent_preds_lvl[3][idx])],
                "sent_L1_correct": s_l1_ok,
                "sent_L3_correct": s_l3_ok,
                "gulf_L1_correct": g_l1_ok,
                "gulf_L3_correct": g_l3_ok,
                "outcome_type": (
                    "L3_hurt_Gulf_ID" if (g_l1_ok and not g_l3_ok)
                    else ("L3_helped_Sentiment" if (s_l3_ok and not s_l1_ok) else "Other_Shift")
                ),
            })
    pd.DataFrame(err_rows).to_csv("results/error_analysis_samples.csv", index=False)

    # Leave-One-Out (LOO) Ablation with 95% Bootstrap CIs & per-metric Holm p-values vs Full L3
    print("\n3. LEAVE-ONE-OUT (LOO) ABLATION RESULTS (14 CONFIGS, N_BOOT=10000):")
    loo_configs = normalizer.get_leave_one_out_configs()
    loo_rows = []
    full_s_preds = sent_preds_lvl[3]
    full_g_preds = gulf_preds_lvl[3]

    for cfg_name, cfg in loo_configs.items():
        tr_x = [normalizer.normalize_with_config(t, cfg) for t in raw_train]
        te_x = [normalizer.normalize_with_config(t, cfg) for t in raw_test]
        sp = fit_predict_tfidf(tr_x, y_sent_tr, te_x)
        gp = fit_predict_tfidf(tr_x, y_gulf_tr, te_x)

        s_stat = bootstrap_compare(y_sent_te, full_s_preds, sp, "macro")
        sg_stat = bootstrap_compare(
            y_sent_te[gulf_mask_te], full_s_preds[gulf_mask_te], sp[gulf_mask_te], "macro"
        )
        g_stat = bootstrap_compare(y_gulf_te, full_g_preds, gp, "binary_pos1")
        loo_rows.append({
            "config": cfg_name,
            "sent_all_f1": s_stat["score"],
            "sent_all_ci_low": s_stat["ci_low"],
            "sent_all_ci_high": s_stat["ci_high"],
            "sent_all_diff_vs_L3": s_stat["diff"],
            "sent_all_p_raw": s_stat["p_raw"],
            "sent_gulf_f1": sg_stat["score"],
            "sent_gulf_ci_low": sg_stat["ci_low"],
            "sent_gulf_ci_high": sg_stat["ci_high"],
            "gulf_cls_f1": g_stat["score"],
            "gulf_cls_ci_low": g_stat["ci_low"],
            "gulf_cls_ci_high": g_stat["ci_high"],
            "gulf_cls_diff_vs_L3": g_stat["diff"],
            "gulf_cls_p_raw": g_stat["p_raw"],
        })

    df_loo = pd.DataFrame(loo_rows)
    for col in ["sent_all_p_raw", "gulf_cls_p_raw"]:
        holm_col = col.replace("_p_raw", "_p_holm")
        df_loo[holm_col] = 1.0
        df_loo.loc[1:, holm_col] = holm(df_loo.loc[1:, col].tolist())
        df_loo[holm_col + "_str"] = df_loo[holm_col].map(fmt_p)
    df_loo.to_csv("results/loo_ablation.csv", index=False)
    print(df_loo[[
        "config", "sent_all_f1", "sent_all_diff_vs_L3", "sent_all_p_holm_str",
        "sent_gulf_f1", "gulf_cls_f1", "gulf_cls_diff_vs_L3", "gulf_cls_p_holm_str"
    ]].to_string(index=False))

    # Unconfounded Tokenizer Fertility
    try:
        fert_rows = evaluate_unconfounded_fertility(
            raw_test, normalizer, ["UBC-NLP/MARBERT", "aubmindlab/bert-base-arabertv02"]
        )
        df_fert = pd.DataFrame(fert_rows)
        df_fert.to_csv("results/tokenizer_fertility.csv", index=False)
        print("\n4. UNCONFOUNDED TOKENIZER FERTILITY:\n", df_fert.to_string(index=False))
    except Exception as e:
        print(f"\n[Info] Install `transformers` for fertility table: {e}")

    # Plot with numeric 95% CI Error Bars
    df_plot = df_levels.iloc[:4].copy()
    x = np.arange(4)
    labels = ["Level 0\n(Raw)", "Level 1\n(Light)", "Level 2\n(MSA Orth)", "Level 3\n(Gulf Phon)"]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for col, low_c, high_c, marker, lbl in [
        ("sent_all_f1", "sent_all_ci_low", "sent_all_ci_high", "o", "Sentiment Macro-F1 (All)"),
        ("sent_gulf_f1", "sent_gulf_ci_low", "sent_gulf_ci_high", "s", "Sentiment Macro-F1 (Gulf)"),
        ("gulf_cls_f1", "gulf_cls_ci_low", "gulf_cls_ci_high", "^", "Gulf Dialect Binary-F1"),
    ]:
        y = df_plot[col].to_numpy()
        yerr = np.vstack([
            np.maximum(0.0, y - df_plot[low_c].to_numpy()),
            np.maximum(0.0, df_plot[high_c].to_numpy() - y),
        ])
        ax.errorbar(x, y, yerr=yerr, marker=marker, capsize=4, linewidth=1.8, label=lbl)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("F1 Score (%) with 95% Bootstrap CI")
    ax.set_title("Effect of Pre-Tokenization Normalization on Sentiment vs. Gulf Dialect ID")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig("results/ablation_chart.png", dpi=300)
    print("\nSaved all CSVs and results/ablation_chart.png successfully!")