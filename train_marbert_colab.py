"""
train_marbert_colab.py
Fine-tunes UBC-NLP/MARBERT across Levels 0, 1, 2, 3 x 3 seeds (42, 43, 44).
- Smoke-test mode: run `SMOKE_TEST=1 python train_marbert_colab.py` to test Level 0, Seed 42 first.
- Full mode: run `python train_marbert_colab.py` (keep in same folder as benchmark_fertility_f1.py).
"""

import gc
import os
import numpy as np
import pandas as pd
import torch
from scipy.stats import mode
from sklearn.metrics import f1_score
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

from benchmark_fertility_f1 import (
    bootstrap_compare,
    encode_labels_safely,
    fmt_p,
    holm,
    load_arsarcasm_v2,
)
from khaleeji_normalizer import KhaleejiNormalizer

MODEL_NAME = "UBC-NLP/MARBERT"


class TweetDataset(Dataset):
    def __init__(self, encodings: dict, labels: np.ndarray) -> None:
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return item


class WeightedTrainer(Trainer):
    """Applies inverse class-frequency cross-entropy for imbalanced Gulf Dialect ID."""

    def __init__(self, *args, class_weights: torch.Tensor = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs: bool = False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        if self.class_weights is not None:
            w = self.class_weights.to(outputs.logits.device)
            loss = torch.nn.functional.cross_entropy(outputs.logits, labels, weight=w)
        else:
            loss = torch.nn.functional.cross_entropy(outputs.logits, labels)
        return (loss, outputs) if return_outputs else loss


def majority_vote_with_seed0_tiebreak(stacked_preds: np.ndarray) -> np.ndarray:
    """Computes majority vote across seeds; breaks 3-way ties using seed 0 (seed=42)."""
    maj, counts = mode(stacked_preds, axis=0, keepdims=False)
    ties = counts == 1
    maj[ties] = stacked_preds[0, ties]
    return maj


def run_marbert_ablation(
    task: str = "sentiment", levels: list = [0, 1, 2, 3], seeds: list = [42, 43, 44]
) -> None:
    os.makedirs("runs", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    normalizer = KhaleejiNormalizer()
    df_tr, df_te = load_arsarcasm_v2()
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)

    y_gulf_tr = (df_tr["dialect"].astype(str).str.strip().str.lower() == "gulf").astype(int).to_numpy()
    y_gulf_te = (df_te["dialect"].astype(str).str.strip().str.lower() == "gulf").astype(int).to_numpy()
    assert y_gulf_tr.sum() > 0 and y_gulf_te.sum() > 0, "Gulf positive count must be > 0 in both splits!"

    if task == "sentiment":
        y_tr, y_te, label_map = encode_labels_safely(df_tr["sentiment"], df_te["sentiment"])
        num_labels = len(label_map)
        class_weights = None
        metric_mode = "macro"
    else:
        y_tr, y_te = y_gulf_tr, y_gulf_te
        num_labels = 2
        n_pos = int(y_tr.sum())
        class_weights = torch.tensor(
            [1.0, float(len(y_tr) - n_pos) / max(1, n_pos)], dtype=torch.float
        )
        metric_mode = "binary_pos1"

    gulf_mask_te = y_gulf_te == 1
    majority_preds_by_lvl: dict = {}
    seed_stats_by_lvl: dict = {}

    for lvl in levels:
        cfg = normalizer.get_level_config(lvl)
        tr_texts = [normalizer.normalize_with_config(str(t), cfg) for t in df_tr["tweet"]]
        te_texts = [normalizer.normalize_with_config(str(t), cfg) for t in df_te["tweet"]]

        enc_tr = tok(tr_texts, truncation=True, padding=True, max_length=96)
        enc_te = tok(te_texts, truncation=True, padding=True, max_length=96)
        ds_tr = TweetDataset(enc_tr, y_tr)
        ds_te = TweetDataset(enc_te, y_te)

        f1_primary_seeds, f1_gulf_sub_seeds, lvl_preds_list = [], [], []

        for seed in seeds:
            pred_path = f"runs/{task}_L{lvl}_s{seed}.npy"
            if os.path.exists(pred_path):
                print(f"[Cached] Loading {pred_path}")
                preds = np.load(pred_path)
            else:
                set_seed(seed)
                model = AutoModelForSequenceClassification.from_pretrained(
                    MODEL_NAME, num_labels=num_labels
                )
                args = TrainingArguments(
                    output_dir=f"./tmp_marbert_{task}_L{lvl}_s{seed}",
                    num_train_epochs=3,
                    per_device_train_batch_size=32,
                    per_device_eval_batch_size=64,
                    learning_rate=2e-5,
                    weight_decay=0.01,
                    fp16=torch.cuda.is_available(),
                    save_strategy="no",
                    logging_strategy="no",
                    seed=seed,
                    report_to="none",
                )
                trainer = WeightedTrainer(
                    model=model, args=args, train_dataset=ds_tr, class_weights=class_weights
                )
                trainer.train()
                logits = trainer.predict(ds_te).predictions
                preds = np.argmax(logits, axis=-1)
                np.save(pred_path, preds)

                del model, trainer
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            lvl_preds_list.append(preds)
            if task == "sentiment":
                f1_primary_seeds.append(f1_score(y_te, preds, average="macro") * 100.0)
                f1_gulf_sub_seeds.append(
                    f1_score(y_te[gulf_mask_te], preds[gulf_mask_te], average="macro") * 100.0
                )
            else:
                f1_primary_seeds.append(
                    f1_score(y_te, preds, pos_label=1, average="binary", zero_division=0) * 100.0
                )
                f1_gulf_sub_seeds.append(np.nan)

        stacked = np.vstack(lvl_preds_list)
        majority_preds_by_lvl[lvl] = majority_vote_with_seed0_tiebreak(stacked)
        ddof = 1 if len(seeds) > 1 else 0
        seed_stats_by_lvl[lvl] = {
            "f1_mean": round(float(np.mean(f1_primary_seeds)), 2),
            "f1_std_ddof1": round(float(np.std(f1_primary_seeds, ddof=ddof)), 2),
            "gulf_sub_mean": (
                round(float(np.mean(f1_gulf_sub_seeds)), 2) if task == "sentiment" else np.nan
            ),
            "gulf_sub_std_ddof1": (
                round(float(np.std(f1_gulf_sub_seeds, ddof=ddof)), 2)
                if task == "sentiment"
                else np.nan
            ),
        }

    if len(levels) < 4:
        print(f"[Smoke Test Complete for {task}] Stats:", seed_stats_by_lvl)
        return

    comparisons = [(0, 0), (1, 0), (2, 1), (3, 2), (3, 0)]
    out_rows = []
    for sys_lvl, ref_lvl in comparisons:
        b_stat = bootstrap_compare(
            y_te, majority_preds_by_lvl[ref_lvl], majority_preds_by_lvl[sys_lvl], metric_mode
        )
        out_rows.append({
            "task": task,
            "comparison": f"L{sys_lvl}_vs_L{ref_lvl}",
            "level": sys_lvl,
            **seed_stats_by_lvl[sys_lvl],
            "ensemble_f1": b_stat["score"],
            "ci_low": b_stat["ci_low"],
            "ci_high": b_stat["ci_high"],
            "diff": b_stat["diff"],
            "p_raw": b_stat["p_raw"],
        })

    df_out = pd.DataFrame(out_rows)
    df_out["p_holm"] = 1.0
    df_out.loc[1:, "p_holm"] = holm(df_out.loc[1:, "p_raw"].tolist())
    df_out["p_holm_str"] = df_out["p_holm"].map(fmt_p)
    df_out.to_csv(f"results/marbert_{task}_results.csv", index=False)
    print(df_out.to_string(index=False))


if __name__ == "__main__":
    is_smoke = os.environ.get("SMOKE_TEST", "0") == "1"
    lvls = [0] if is_smoke else [0, 1, 2, 3]
    sds = [42] if is_smoke else [42, 43, 44]
    run_marbert_ablation(task="sentiment", levels=lvls, seeds=sds)
    run_marbert_ablation(task="dialect_gulf", levels=lvls, seeds=sds)