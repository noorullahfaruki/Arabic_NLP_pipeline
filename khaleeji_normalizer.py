"""
khaleeji_normalizer.py
Finalized 4-Level & Leave-One-Out Ablation Normalizer for Khaleeji Arabic NLP.
"""

import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, fields, replace
from typing import Any, Dict, List, Tuple


@dataclass(frozen=True)
class AblationConfig:
    """Immutable switches for preset levels and leave-one-out (LOO) ablations."""
    fix_unicode_nfkc: bool = True
    strip_urls_and_mentions: bool = True
    strip_tatweel_and_diacritics: bool = True
    fix_keyboard_leaks: bool = True
    farsi_yeh_final_to_maqsura: bool = False  # True: word-final ی (U+06CC) -> ى (U+0649)
    unify_digits: bool = True
    compress_elongation: bool = True
    max_repeat: int = 2  # 2 preserves الله and هه; 1 collapses 3+ repeats to 1 char
    norm_alif: bool = False
    norm_alif_maqsura: bool = False
    norm_teh_marbuta: bool = False
    norm_hamzas: bool = False
    norm_gaf_to_qaf: bool = False        # Gulf phonetic reflex: گ (U+06AF) -> ق (U+0642)
    norm_gaf_to_kaf_camel: bool = False  # Extended-to-basic baseline: گ (U+06AF) -> ك (U+0643)
    norm_tcheh_to_kaf: bool = False      # Gulf phonetic reflex: چ (U+0686) -> ك (U+0643)
    norm_other_perso_arabic: bool = False  # پ (U+067E) -> ب (U+0628), ڤ (U+06A4) -> ف (U+0641)

    def __post_init__(self) -> None:
        if self.norm_gaf_to_qaf and self.norm_gaf_to_kaf_camel:
            raise ValueError(
                "Conflicting config: norm_gaf_to_qaf and norm_gaf_to_kaf_camel cannot both be True."
            )
        if self.max_repeat < 1:
            raise ValueError("max_repeat must be >= 1.")


class KhaleejiNormalizer:
    """
    Executes multi-stage Arabic normalization and tracks harmless (Level-1) vs.
    rule-based proxy ambiguous (Level-2/3) vocabulary merges weighted by token frequency.
    """

    def __init__(self) -> None:
        # 1. Persian/Urdu Keyboard Leaks (Farsi Yeh U+06CC handled via lookahead)
        self.keyboard_base_map: Dict[str, str] = {
            "\u06a9": "\u0643",  # Keheh (ک) -> Arabic Kaf (ك)
            "\u06aa": "\u0643",  # Swash Kaf (ڪ) -> Arabic Kaf (ك)
            "\u06d2": "\u064a",  # Yeh Barree (ے) -> Arabic Yeh (ي)
            "\u06c1": "\u0647",  # Heh Goal (ہ) -> Arabic Heh (ه)
            "\u06be": "\u0647",  # Heh Doachashmee (ھ) -> Arabic Heh (ه)
            "\u06d5": "\u0629",  # Kurdish/Uyghur Ae (ە) -> Teh Marbuta (ة)
        }
        self.trans_keyboard_base = str.maketrans(self.keyboard_base_map)

        # Matches Farsi Yeh (U+06CC) ONLY when NOT followed by an Arabic letter
        # Correctly triggers before Arabic punctuation (؟ U+061F, ، U+060C), spaces, or EOF
        self.re_farsi_yeh_final = re.compile(
            r"\u06cc(?![\u0621-\u063A\u0641-\u064A\u066E-\u06D3])"
        )

        # 2. Indo-Arabic (U+0660..U+0669) & Eastern Indo-Arabic (U+06F0..U+06F9) -> ASCII 0-9
        self.digit_map: Dict[str, str] = {}
        for i in range(10):
            self.digit_map[chr(0x0660 + i)] = str(i)
            self.digit_map[chr(0x06F0 + i)] = str(i)
        self.trans_digits = str.maketrans(self.digit_map)

        # 3. Orthographic Variant Maps
        self.trans_alif = str.maketrans({
            "\u0622": "\u0627",  # آ -> ا
            "\u0623": "\u0627",  # أ -> ا
            "\u0625": "\u0627",  # إ -> ا
            "\u0671": "\u0627",  # ٱ -> ا
        })
        self.trans_alif_maqsura = str.maketrans({"\u0649": "\u064a"})  # ى -> ي
        self.trans_teh_marbuta = str.maketrans({"\u0629": "\u0647"})   # ة -> ه
        self.trans_hamzas = str.maketrans({
            "\u0624": "\u0621",  # ؤ -> ء
            "\u0626": "\u0621",  # ئ -> ء
        })

        # 4. Split Khaleeji Phonetic Maps
        self.trans_gaf_qaf = str.maketrans({"\u06af": "\u0642"})   # گ -> ق
        self.trans_gaf_kaf = str.maketrans({"\u06af": "\u0643"})   # گ -> ك
        self.trans_tcheh_kaf = str.maketrans({"\u0686": "\u0643"}) # چ -> ك
        self.trans_other_ext = str.maketrans({
            "\u067e": "\u0628",  # پ -> ب
            "\u06a4": "\u0641",  # ڤ -> ف
        })

        # 5. Compiled Regular Expressions
        self.re_tatweel_diacritics = re.compile(r"[\u0640\u064B-\u065F\u0670]")
        self.re_urls_mentions = re.compile(r"(https?://\S+|www\.\S+|@[A-Za-z0-9_]+)")
        self.re_elongation = re.compile(r"([\u0621-\u063A\u0641-\u064A\u0671-\u06D3])\1{2,}")
        self.re_whitespace = re.compile(r"\s+")
        # Excludes Indo-Arabic digits (U+0660..U+0669) while keeping internal tatweel (U+0640)
        self.re_arabic_words = re.compile(r"[\u0621-\u065F\u0670-\u06D3]+")

    def get_level_config(self, level: int) -> AblationConfig:
        """Returns canonical AblationConfig for Levels 0, 1, 2, and 3."""
        if level == 0:
            return AblationConfig(
                fix_unicode_nfkc=False,
                strip_urls_and_mentions=False,
                strip_tatweel_and_diacritics=False,
                fix_keyboard_leaks=False,
                unify_digits=False,
                compress_elongation=False,
            )
        elif level == 1:
            return AblationConfig(max_repeat=2)
        elif level == 2:
            return AblationConfig(
                max_repeat=2,
                norm_alif=True,
                norm_alif_maqsura=True,
                norm_teh_marbuta=True,
                norm_hamzas=True,
            )
        elif level == 3:
            return AblationConfig(
                max_repeat=2,
                norm_alif=True,
                norm_alif_maqsura=True,
                norm_teh_marbuta=True,
                norm_hamzas=True,
                norm_gaf_to_qaf=True,
                norm_tcheh_to_kaf=True,
                norm_other_perso_arabic=True,
            )
        raise ValueError(f"Unsupported level={level}. Choose 0, 1, 2, or 3.")

    def normalize_with_config(self, text: str, cfg: AblationConfig) -> str:
        """Applies normalization pipeline according to AblationConfig."""
        if not text:
            return ""

        if cfg.fix_unicode_nfkc:
            text = unicodedata.normalize("NFKC", text)

        if cfg.strip_urls_and_mentions:
            text = self.re_urls_mentions.sub(" ", text)

        # Strip tatweel & diacritics BEFORE keyboard leak mapping so علیـ and یـا resolve accurately
        if cfg.strip_tatweel_and_diacritics:
            text = self.re_tatweel_diacritics.sub("", text)

        if cfg.fix_keyboard_leaks:
            text = text.translate(self.trans_keyboard_base)
            if cfg.farsi_yeh_final_to_maqsura:
                text = self.re_farsi_yeh_final.sub("\u0649", text)
            text = text.replace("\u06cc", "\u064a")

        if cfg.unify_digits:
            text = text.translate(self.trans_digits)

        if cfg.compress_elongation:
            text = self.re_elongation.sub(lambda m: m.group(1) * cfg.max_repeat, text)

        if cfg.norm_alif:
            text = text.translate(self.trans_alif)

        if cfg.norm_alif_maqsura:
            text = text.translate(self.trans_alif_maqsura)

        if cfg.norm_teh_marbuta:
            text = text.translate(self.trans_teh_marbuta)

        if cfg.norm_hamzas:
            text = text.translate(self.trans_hamzas)

        if cfg.norm_gaf_to_qaf:
            text = text.translate(self.trans_gaf_qaf)
        elif cfg.norm_gaf_to_kaf_camel:
            text = text.translate(self.trans_gaf_kaf)

        if cfg.norm_tcheh_to_kaf:
            text = text.translate(self.trans_tcheh_kaf)

        if cfg.norm_other_perso_arabic:
            text = text.translate(self.trans_other_ext)

        # Always re-apply elongation compression if enabled (catches ى->ي, گ->ق, etc.)
        if cfg.compress_elongation:
            text = self.re_elongation.sub(lambda m: m.group(1) * cfg.max_repeat, text)

        return self.re_whitespace.sub(" ", text).strip()

    def normalize(self, text: str, level: int = 1) -> str:
        """Preset dispatcher for levels 0, 1, 2, and 3."""
        return self.normalize_with_config(text, self.get_level_config(level))

    def get_leave_one_out_configs(self) -> Dict[str, AblationConfig]:
        """Generates Leave-One-Out (LOO) configs from full Level-3 config for ablation tables."""
        full_cfg = self.get_level_config(3)
        loo_map: Dict[str, AblationConfig] = {"Full_Level_3": full_cfg}
        toggle_fields = [
            f.name for f in fields(AblationConfig)
            if f.type is bool and getattr(full_cfg, f.name) is True
        ]
        for fname in toggle_fields:
            loo_map[f"LOO_minus_{fname}"] = replace(full_cfg, **{fname: False})
        return loo_map

    def compute_vocab_merges(self, texts: List[str], level: int) -> Dict[str, Any]:
        """
        Separates harmless Level-1 noise merges (encoding/tatweel/elongation) from
        rule-based proxy ambiguous Level-2/3 merges, weighted by token frequency.
        """
        cfg_target = self.get_level_config(level)
        cfg_l1 = self.get_level_config(1)

        raw_counts: Counter = Counter()
        for doc in texts:
            raw_counts.update(self.re_arabic_words.findall(doc))

        target_to_raw: Dict[str, set] = defaultdict(set)
        target_to_l1: Dict[str, set] = defaultdict(set)

        for raw_w in raw_counts:
            norm_target = self.normalize_with_config(raw_w, cfg_target)
            norm_l1 = self.normalize_with_config(raw_w, cfg_l1)
            if norm_target:
                target_to_raw[norm_target].add(raw_w)
                if norm_l1:
                    target_to_l1[norm_target].add(norm_l1)

        raw_vocab_size = len(raw_counts)
        norm_vocab_size = len(target_to_raw)
        total_tokens = max(1, sum(raw_counts.values()))

        harmless_collisions: List[Tuple[str, List[str], int]] = []
        ambiguous_collisions: List[Tuple[str, List[str], int]] = []
        affected_ambiguous_tokens = 0

        for norm_w, orig_set in target_to_raw.items():
            if len(orig_set) > 1:
                tok_freq = sum(raw_counts[w] for w in orig_set)
                entry = (norm_w, sorted(list(orig_set)), tok_freq)
                if len(target_to_l1[norm_w]) == 1:
                    harmless_collisions.append(entry)
                else:
                    ambiguous_collisions.append(entry)
                    affected_ambiguous_tokens += tok_freq

        harmless_collisions.sort(key=lambda x: x[2], reverse=True)
        ambiguous_collisions.sort(key=lambda x: x[2], reverse=True)

        return {
            "level": level,
            "raw_vocab_size": raw_vocab_size,
            "norm_vocab_size": norm_vocab_size,
            "merged_word_types": raw_vocab_size - norm_vocab_size,
            "harmless_merge_groups": len(harmless_collisions),
            "ambiguous_merge_groups": len(ambiguous_collisions),
            "ambiguous_token_share_pct": round(100.0 * affected_ambiguous_tokens / total_tokens, 2),
            "top_harmless_collisions": harmless_collisions[:5],
            "top_ambiguous_collisions": ambiguous_collisions[:5],
        }