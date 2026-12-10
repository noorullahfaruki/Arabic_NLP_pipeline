"""
tests/test_normalizer.py
Unit test suite using explicit Unicode hex escapes so copy-paste never alters scripts.
Run via: python -m pytest tests/test_normalizer.py
"""

from dataclasses import replace
import pytest
from khaleeji_normalizer import AblationConfig, KhaleejiNormalizer


def test_post_init_validation() -> None:
    with pytest.raises(ValueError):
        AblationConfig(norm_gaf_to_qaf=True, norm_gaf_to_kaf_camel=True)
    with pytest.raises(ValueError):
        AblationConfig(max_repeat=0)


def test_digits_and_multi_zeros_preserved() -> None:
    norm = KhaleejiNormalizer()
    raw = "\u0627\u0644\u0633\u0639\u0631 \u06f4\u06f5\u06f0\u06f0 \u0631\u064a\u0627\u0644 \u0648 \u0661\u0660\u0660\u0660 \u062f\u0631\u0647\u0645 1000%"
    out = norm.normalize(raw, level=1)
    assert "4500" in out and "1000" in out and "1000%" in out


def test_allah_and_laughter_preserved_with_max_repeat_2() -> None:
    norm = KhaleejiNormalizer()
    # اللللله (5 Lams) -> الله (2 Lams); ههههههه -> هه
    raw = "\u064a\u0627 \u0627\u0644\u0644\u0644\u0644\u0644\u0647 \u0647\u0647\u0647\u0647\u0647\u0647\u0647"
    assert norm.normalize(raw, level=1) == "\u064a\u0627 \u0627\u0644\u0644\u0647 \u0647\u0647"
    cfg_rep1 = replace(norm.get_level_config(1), max_repeat=1)
    assert norm.normalize_with_config(raw, cfg_rep1) == "\u064a\u0627 \u0627\u0644\u0647 \u0647"


def test_farsi_yeh_final_with_arabic_punct_and_tatweel() -> None:
    norm = KhaleejiNormalizer()
    cfg = replace(norm.get_level_config(1), farsi_yeh_final_to_maqsura=True)

    # علی (\u0639\u0644\u06cc) before EOF, ؟ (\u061f), ، (\u060c), space, and tatweel (\u0640) -> على (\u0639\u0644\u0649)
    expected_ala = "\u0639\u0644\u0649"
    assert norm.normalize_with_config("\u0639\u0644\u06cc", cfg) == expected_ala
    assert norm.normalize_with_config("\u0639\u0644\u06cc\u061f", cfg) == expected_ala + "\u061f"
    assert norm.normalize_with_config("\u0639\u0644\u06cc\u060c", cfg) == expected_ala + "\u060c"
    assert norm.normalize_with_config("\u0639\u0644\u06cc\u0640", cfg) == expected_ala
    assert norm.normalize_with_config("\u0639\u0644\u06cc \u0627\u0644\u0628\u064a\u062a", cfg) == expected_ala + " \u0627\u0644\u0628\u064a\u062a"

    # Medial یـا (\u06cc\u0640\u0627) must become يا (\u064a\u0627), NOT ىا (\u0649\u0627)
    assert norm.normalize_with_config("\u06cc\u0640\u0627", cfg) == "\u064a\u0627"


def test_digits_excluded_from_vocab_stats_and_tatweel_kept_intact() -> None:
    norm = KhaleejiNormalizer()
    corpus = [
        "\u0664\u0665\u0660\u0660 \u0641\u0642\u0640\u0640\u0640\u0637",
        "\u06f4\u06f5\u06f0\u06f0 \u0641\u0642\u0637",
    ]
    stats = norm.compute_vocab_merges(corpus, level=1)
    assert stats["raw_vocab_size"] == 2
    assert stats["norm_vocab_size"] == 1
    assert stats["harmless_merge_groups"] == 1
    assert stats["ambiguous_merge_groups"] == 0


def test_harmless_vs_ambiguous_collision_separation() -> None:
    norm = KhaleejiNormalizer()
    # شلونکم vs شلونكم (Harmless L1) | كتابة vs كتابه (Ambiguous L2) | قال vs گال (Ambiguous L3)
    corpus = [
        "\u0634\u0644\u0648\u0646\u06a9\u0645 \u0643\u062a\u0627\u0628\u0629 \u0642\u0627\u0644",
        "\u0634\u0644\u0648\u0646\u0643\u0645 \u0643\u062a\u0627\u0628\u0647 \u06af\u0627\u0644",
    ]
    s1 = norm.compute_vocab_merges(corpus, level=1)
    s3 = norm.compute_vocab_merges(corpus, level=3)
    assert s1["harmless_merge_groups"] == 1 and s1["ambiguous_merge_groups"] == 0
    assert s3["harmless_merge_groups"] == 1 and s3["ambiguous_merge_groups"] == 2


def test_second_elongation_pass_after_alif_maqsura() -> None:
    norm = KhaleejiNormalizer()
    # يىى (\u064a\u0649\u0649) -> ييي after ى->ي -> compressed to يي (max_repeat=2)
    assert norm.normalize("\u064a\u0649\u0649", level=2) == "\u064a\u064a"