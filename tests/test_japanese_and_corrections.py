from __future__ import annotations

from app.core.japanese import (
    apply_line_fixes,
    detect_script_language,
    expand_glossary_variants,
    katakana_to_hiragana,
    normalize_for_search,
    resolve_target_language,
)
from app.models.schemas import LineFix, TranscriptLine


def test_japanese_and_multilingual_script_detection() -> None:
    assert detect_script_language("おはようございます、本日の会議を始めます。") == "ja"
    assert detect_script_language("リアルタイム翻訳システム") == "ja"
    assert detect_script_language("Good morning, let's start today's standup.") == "en"
    assert detect_script_language("안녕하세요 반갑습니다") == "ko"
    assert detect_script_language("株式会社東京システム") == "ja"


def test_bidirectional_ja_en_auto_flip() -> None:
    # Default target is 'ja': English -> Japanese, Japanese -> English automatically!
    assert resolve_target_language("en", "ja", primary_pair=("ja", "en"), auto_flip=True) == "ja"
    assert resolve_target_language("ja", "ja", primary_pair=("ja", "en"), auto_flip=True) == "en"
    assert resolve_target_language("en", "en", primary_pair=("ja", "en"), auto_flip=True) == "ja"
    # Third language (Spanish) -> translates to requested target ('ja')
    assert resolve_target_language("es", "ja", primary_pair=("ja", "en"), auto_flip=True) == "ja"
    # When auto_flip=False, preserves requested target
    assert resolve_target_language("ja", "ja", primary_pair=("ja", "en"), auto_flip=False) == "ja"


def test_kana_normalization_and_homophone_expansion() -> None:
    assert katakana_to_hiragana("モラ") == "もら"
    assert normalize_for_search("ＡＰＩ仕様書") == "api仕様書"
    assert normalize_for_search("タナカ") == normalize_for_search("たなか")

    glossary = [
        {
            "term": "Morpho",
            "reading": "モルフォ",
            "translation": "モルフォ",
            "heard": ["モラ", "莫拉", "Mora"],
        }
    ]
    variants = expand_glossary_variants("モラ", glossary)
    assert "morpho" in variants
    assert "もら" in variants
    assert "もるふぉ" in variants


def test_cicada_line_fixes_and_shown_property() -> None:
    raw = "モラの新しいモデルをテストします。"
    fixes = [
        LineFix(**{"from": "モラ", "to": "Morpho", "user": True}),
        LineFix(**{"from": "モデル", "to": "Model", "ask": True}),  # pending ask -> not applied yet
    ]
    line = TranscriptLine(
        id="h1-0",
        speaker="them",
        src=raw,
        srcLang="ja",
        dst="We will test Morpho's new model.",
        dstLang="en",
        t=2.4,
        fixes=fixes,
    )
    assert line.src == raw
    assert line.shown == "Morphoの新しいモデルをテストします。"

    # Rejected fix (`off=True`) is not applied
    rejected = [{"from": "モラ", "to": "Morpho", "off": True}]
    assert apply_line_fixes(raw, rejected) == raw
