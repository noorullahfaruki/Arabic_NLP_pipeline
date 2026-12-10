# diagnostics_unk.py
from collections import Counter
from dataclasses import replace

import pandas as pd
from transformers import AutoTokenizer

from khaleeji_normalizer import KhaleejiNormalizer

norm = KhaleejiNormalizer()
df = pd.read_csv("data/arsarcasm_v2_test.csv")
base = [norm.re_whitespace.sub(" ", norm.re_urls_mentions.sub(" ", str(t))).strip() for t in df["tweet"]]
n_words = sum(len(t.split()) for t in base if t)
toks = {
    "MARBERT": AutoTokenizer.from_pretrained("UBC-NLP/MARBERT"),
    "AraBERTv02": AutoTokenizer.from_pretrained("aubmindlab/bert-base-arabertv02"),
}

def stats(tok, docs):
    ids = tok(docs, add_special_tokens=False)["input_ids"]
    total = sum(len(x) for x in ids)
    unk = sum(x.count(tok.unk_token_id) for x in ids)
    return total, round(total / n_words, 4), round(100.0 * unk / max(1, total), 4), unk

def run(name, docs):
    out = [f"{name:<34}"]
    for tname, tok in toks.items():
        total, fert, unk_pct, unk = stats(tok, docs)
        out.append(f"{tname}: subwords={total} fert={fert} UNK={unk_pct}% ({unk})")
    print(" | ".join(out))

def apply(cfg):
    return [norm.normalize_with_config(t, cfg) for t in base]

l0 = replace(norm.get_level_config(0), strip_urls_and_mentions=False)
l1 = replace(norm.get_level_config(1), strip_urls_and_mentions=False)

print("=== A. Which Level-1 switch removes [UNK]? (switch OFF from Level 1) ===")
run("L0 (raw)", apply(l0))
run("L1 (all switches on)", apply(l1))
for sw in ["fix_unicode_nfkc", "strip_tatweel_and_diacritics", "fix_keyboard_leaks",
           "unify_digits", "compress_elongation"]:
    run(f"L1 minus {sw}", apply(replace(l1, **{sw: False})))

print("\n=== B. What if '#' and '_' were split off? (diagnostic only) ===")
l1_docs = apply(l1)
run("L1", l1_docs)
run("L1 + '#' -> space", [d.replace("#", " ") for d in l1_docs])
run("L1 + '#' and '_' -> space", [d.replace("#", " ").replace("_", " ") for d in l1_docs])

print("\n=== C. Characters MARBERT maps to [UNK] at Level 1 (test set) ===")
tok = toks["MARBERT"]
counts = Counter(ch for ch in " ".join(l1_docs) if not ch.isspace())
unk_chars = {ch: n for ch, n in counts.items() if tok.unk_token_id in tok.encode(ch, add_special_tokens=False)}
print("distinct characters:", len(counts), "| that become [UNK]:", len(unk_chars))
for ch, n in sorted(unk_chars.items(), key=lambda x: -x[1])[:25]:
    print(f"  {ch!r:<8} U+{ord(ch):04X}  x{n}")