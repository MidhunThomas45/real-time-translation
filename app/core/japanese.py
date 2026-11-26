from __future__ import annotations

import re
import unicodedata
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from app.core.config import LANGUAGE_MAP


_HIRAGANA_RE = re.compile(r"[\u3040-\u309F]")
_KATAKANA_RE = re.compile(r"[\u30A0-\u30FF\uFF66-\uFF9F]")
_CJK_RE = re.compile(r"[\u4E00-\u9FFF]")
_HANGUL_RE = re.compile(r"[\uAC00-\uD7AF\u1100-\u11FF]")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
_THAI_RE = re.compile(r"[\u0E00-\u0E7F]")
_JA_PUNCT_OR_KANJI_HINTS = ("々", "〆", "ヶ", "円", "様", "株式会社", "御中")


def normalize_lang_code(code: Optional[str], default: str = "en") -> str:
    if not code:
        return default
    cleaned = code.strip()
    if cleaned.lower() == "auto":
        return "auto"
    lower = cleaned.lower()
    if lower in ("jp", "ja-jp", "jpn", "japanese"):
        return "ja"
    if lower in ("en-us", "en-gb", "eng", "english"):
        return "en"
    if lower in ("zh-cn", "zh-hans", "chinese"):
        return "zh"
    if lower in ("zh-tw", "zh-hant"):
        return "zh-TW"
    if lower in ("kr", "ko-kr", "korean"):
        return "ko"
    if lower in LANGUAGE_MAP:
        return str(LANGUAGE_MAP[lower]["code"])
    return lower.split("-")[0]


def language_display_name(code: str) -> str:
    norm = normalize_lang_code(code)
    entry = LANGUAGE_MAP.get(norm.lower())
    if entry:
        return f"{entry['name']} ({entry['nativeName']})"
    return norm


def detect_script_language(text: str) -> Optional[str]:
    """Zero-latency script detector tuned for Japanese, English, and CJK streams."""
    sample = text.strip()
    if not sample:
        return None
    if _HIRAGANA_RE.search(sample) or _KATAKANA_RE.search(sample):
        return "ja"
    if _HANGUL_RE.search(sample):
        return "ko"
    if _DEVANAGARI_RE.search(sample):
        return "hi"
    if _ARABIC_RE.search(sample):
        return "ar"
    if _THAI_RE.search(sample):
        return "th"
    if _CYRILLIC_RE.search(sample):
        return "ru"
    if _CJK_RE.search(sample):
        if any(tok in sample for tok in _JA_PUNCT_OR_KANJI_HINTS):
            return "ja"
        return "zh"
    # Pure ASCII letters -> high-confidence English unless overridden by LLM detection
    ascii_letters = sum(1 for ch in sample if "a" <= ch.lower() <= "z")
    non_ascii_letters = sum(1 for ch in sample if ord(ch) > 127 and ch.isalpha())
    if ascii_letters >= 2 and non_ascii_letters == 0:
        return "en"
    return None


def resolve_target_language(
    detected_source: str,
    requested_target: str,
    primary_pair: Tuple[str, str] = ("ja", "en"),
    auto_flip: bool = True,
) -> str:
    """
    Cicada bidirectional interpreting rule with Japanese <-> English primary focus:
    If source language equals requested target language and auto_flip is enabled,
    automatically translate into the counterpart language of the primary pair (JA <-> EN).
    """
    src = normalize_lang_code(detected_source, default="en")
    dst = normalize_lang_code(requested_target, default="ja")
    if not auto_flip or src != dst:
        return dst
    p1, p2 = normalize_lang_code(primary_pair[0]), normalize_lang_code(primary_pair[1])
    if src == p1:
        return p2
    if src == p2:
        return p1
    return "en" if src != "en" else "ja"


def katakana_to_hiragana(text: str) -> str:
    """Normalizes half/full-width forms and converts Katakana to Hiragana for unified JA search."""
    nfkc = unicodedata.normalize("NFKC", text)
    chars: List[str] = []
    for ch in nfkc:
        cp = ord(ch)
        if 0x30A1 <= cp <= 0x30F6:
            chars.append(chr(cp - 0x60))
        else:
            chars.append(ch)
    return "".join(chars)


def normalize_for_search(text: str) -> str:
    """Normalizes English case, full-width characters, and Japanese Kana variants."""
    if not text:
        return ""
    hira = katakana_to_hiragana(text).lower()
    # Collapse whitespace for Japanese/English mixed token matching
    return re.sub(r"\s+", " ", hira).strip()


def apply_line_fixes(src: str, fixes: Optional[Sequence[Dict[str, object]]]) -> str:
    """
    Mirrors Cicada's Correction.Apply(fixes, src):
    `src` remains untouched as originally heard; applied fixes (`ask != True` and `off != True`)
    produce `shown` for display, notes, search, and export.
    """
    if not fixes or not src:
        return src
    result = src
    for fix in fixes:
        if fix.get("ask") is True or fix.get("off") is True:
            continue
        from_str = str(fix.get("from") or "")
        to_str = str(fix.get("to") or "")
        if from_str and from_str != to_str:
            result = result.replace(from_str, to_str)
    return result


def expand_glossary_variants(
    query: str, glossary_terms: Iterable[Dict[str, object]]
) -> List[str]:
    """
    Cicada TranscriptSearch homophone/variant expansion:
    If the user searches a canonical glossary name (e.g. 'Morpho' or '田中') or one of its
    misheard variants ('モラ', 'タナカ'), expand the search needles to match all forms.
    """
    norm_q = normalize_for_search(query)
    if not norm_q:
        return []
    variants = {norm_q}
    for term in glossary_terms:
        canonical = normalize_for_search(str(term.get("name") or term.get("term") or ""))
        reading = normalize_for_search(str(term.get("reading") or ""))
        translation = normalize_for_search(str(term.get("translation") or ""))
        heard_raw = term.get("heard") or []
        heard_norms = [normalize_for_search(str(h)) for h in heard_raw if h]
        cluster = {x for x in [canonical, reading, translation, *heard_norms] if x}
        if any(norm_q in member or member in norm_q for member in cluster if len(member) >= 2):
            variants.update(cluster)
    return sorted(variants, key=len, reverse=True)
