"""
run_diagnostics.py
Fast (<15s) diagnostic checks to verify per-rule fertility, @mentions,
residual [UNK] causes, Perso-Arabic frequency, and dummy baseline F1.
"""

import re
import unicodedata
from collections import Counter
from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from transformers import AutoTokenizer

from benchmark_fertility_f1 import load_arsarcasm_v2
from khaleeji_normalizer import KhaleejiNormalizer

norm = KhaleejiNormalizer()
df_tr, df_te = load_arsarcasm_v2()
tr_texts = df_tr["tweet"].astype(str).tolist()
te_texts = df_te["tweet"].astype(str).tolist()

print("=" * 80)
print("1. @MENTION & URL AUDIT (Train + Test)")
re_mention = re.compile(r"@[A-Za-z0-9_]+")
re_url = re.compile(r"(?:https?://\S+|www\.\S+)")
tr_m = [m for t in tr_texts for m in re_mention.findall(t)]
te_m = [m for t in te_texts for m in re_mention.findall(t)]
print(f"Train mentions: {len(tr_m)} total, {len(set(tr_m))} unique | Top 10: {Counter(tr_m).most_common(10)}")
print(f"Test  mentions: {len(te_m)} total, {len(set(te_m))} unique | Top 10: {Counter(te_m).most_common(10)}")
print(f"Train URLs: {sum(len(re_url.findall(t)) for t in tr_texts)} | Test URLs: {sum(len(re_url.findall(t)) for t in te_texts)}")

print("\n" + "=" * 80)
print("2. PERSO-ARABIC CHARACTER FREQUENCY (گ چ پ ڤ)")
perso_chars = {"\u06af": "Gaf(گ)", "\u0686": "Tcheh(چ)", "\u067e": "Peh(پ)", "\u06a4": "Veh(ڤ)"}
for split_name, texts in [("Train", tr_texts), ("Test", te_texts)]:
    counts = {name: sum(t.count(ch) for t in texts) for ch, name in perso_chars.items()}
    tweets_with = sum(1 for t in texts if any(ch in t for ch in perso_chars))
    print(f"{split_name}: {counts} | Tweets containing >=1: {tweets_with}/{len(texts)}")

print("\n" + "=" * 80)
print("3. DUMMY PREDICT-ALL-GULF BASELINE & LEVEL_METRICS CIs")
y_gulf_te = (df_te["dialect"].astype(str).str.strip().str.lower() == "gulf").astype(int).to_numpy()
dummy_f1 = f1_score(y_gulf_te, np.ones_like(y_gulf_te), pos_label=1, average="binary") * 100.0
print(f"Predict-All-Gulf Dummy Binary-F1 (Test, {y_gulf_te.sum()}/{len(y_gulf_te)} pos): {dummy_f1:.2f}%")
try:
    df_lvl = pd.read_csv("results/level_metrics.csv")
    print(df_lvl[["comparison", "sent_all_f1", "sent_all_ci_low", "sent_all_ci_high",
                  "gulf_cls_f1", "gulf_cls_ci_low", "gulf_cls_ci_high", "gulf_cls_p_holm_str"]].to_string(index=False))
except Exception as e:
    print("Could not load results/level_metrics.csv:", e)

print("\n" + "=" * 80)
print("4. PER-RULE LEVEL-2 SUBWORD FERTILITY (Unconfounded 50,112-word denominator)")
base_texts = [
    norm.re_whitespace.sub(" ", norm.re_urls_mentions.sub(" ", t)).strip()
    for t in te_texts
]
fixed_words = sum(len(t.split()) for t in base_texts if t)
l1_cfg = replace(norm.get_level_config(1), strip_urls_and_mentions=False)
l2_cfg = replace(norm.get_level_config(2), strip_urls_and_mentions=False)

configs = [
    ("L1_base", l1_cfg),
    ("L1 + norm_alif", replace(l1_cfg, norm_alif=True)),
    ("L1 + norm_alif_maqsura", replace(l1_cfg, norm_alif_maqsura=True)),
    ("L1 + norm_teh_marbuta", replace(l1_cfg, norm_teh_marbuta=True)),
    ("L1 + norm_hamzas", replace(l1_cfg, norm_hamzas=True)),
    ("L2_all_four", l2_cfg),
]

tok_m = AutoTokenizer.from_pretrained("UBC-NLP/MARBERT")
tok_a = AutoTokenizer.from_pretrained("aubmindlab/bert-base-arabertv02")

for name, cfg in configs:
    docs = [norm.normalize_with_config(t, cfg) for t in base_texts]
    m_sub = sum(len(tok_m.encode(d, add_special_tokens=False)) for d in docs if d)
    a_sub = sum(len(tok_a.encode(d, add_special_tokens=False)) for d in docs if d)
    print(f"{name:24s} | MARBERT: {m_sub:6d} ({m_sub/fixed_words:.4f}) | AraBERTv02: {a_sub:6d} ({a_sub/fixed_words:.4f})")

print("\n" + "=" * 80)
print("5. RESIDUAL [UNK] BREAKDOWN ON MARBERT AT LEVEL 1")
unk_id = tok_m.unk_token_id
unk_cats = Counter()
sample_unk_words = []
total_unk_tokens = 0

for t in base_texts:
    d = norm.normalize_with_config(t, l1_cfg)
    for w in d.split():
        ids = tok_m.encode(w, add_special_tokens=False)
        n_unk = sum(1 for i in ids if i == unk_id)
        if n_unk > 0:
            total_unk_tokens += n_unk
            if len(sample_unk_words) < 20:
                sample_unk_words.append(w)
            if any(ord(c) > 0xFFFF or unicodedata.category(c) == "So" for c in w):
                unk_cats["Emoji_or_Symbol"] += n_unk
            elif any("a" <= c.lower() <= "z" for c in w):
                unk_cats["Latin_or_Mixed"] += n_unk
            elif any("\u0600" <= c <= "\u06FF" for c in w):
                unk_cats["Arabic_Script_OOV"] += n_unk
            else:
                unk_cats["Other_Punct_or_Digits"] += n_unk

print(f"Total [UNK] tokens at Level 1: {total_unk_tokens}")
for cat, cnt in unk_cats.most_common():
    print(f"  {cat:25s}: {cnt:5d} ({100.0 * cnt / max(1, total_unk_tokens):.1f}%)")
print("Sample [UNK]-producing tokens:", sample_unk_words[:15])