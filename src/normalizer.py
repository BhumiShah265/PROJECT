"""Text, unit, spelling, brand, category, and promotional phrase normalization."""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable

from rapidfuzz import fuzz

# Common marketplace spelling mistakes and singular/plural variants
TYPO_MAP: dict[str, str] = {
    "smartphoen": "smartphone",
    "smartphne": "smartphone",
    "smartpone": "smartphone",
    "smarphone": "smartphone",
    "earbudss": "earbuds",
    "earbud": "earbuds",
    "botle": "bottle",
    "bottel": "bottle",
    "headphon": "headphones",
    "headphone": "headphones",
    "smartwach": "smartwatch",
    "smrtwatch": "smartwatch",
    "wireles": "wireless",
    "wirless": "wireless",
    "blutooth": "bluetooth",
    "bluetoth": "bluetooth",
    "batery": "battery",
    "battry": "battery",
    "chargerr": "charger",
    "backpak": "backpack",
    "backpcak": "backpack",
    "inducton": "induction",
    "cooktp": "cooktop",
    "kettl": "kettle",
    "grinderz": "grinder",
    "shoes": "shoe",
    "covers": "cover",
    "jars": "jar",
    "liters": "l",
    "liter": "l",
    "litres": "l",
    "litre": "l",
    "ltrs": "l",
    "ltr": "l",
    "watts": "w",
    "watt": "w",
}

# Category aliases for compatible blocking across sellers
CATEGORY_SYNONYMS: dict[str, str] = {
    "mobile": "mobiles",
    "mobiles": "mobiles",
    "phone": "mobiles",
    "phones": "mobiles",
    "smartphone": "mobiles",
    "smartphones": "mobiles",
    "mobile accessories": "mobile_accessories",
    "mobile accessory": "mobile_accessories",
    "phone accessories": "mobile_accessories",
    "accessories": "mobile_accessories",
    "audio": "audio",
    "headphones": "audio",
    "earbuds": "audio",
    "bag": "bags",
    "bags": "bags",
    "backpacks": "bags",
    "electronic": "electronics",
    "electronics": "electronics",
    "footwear": "footwear",
    "shoes": "footwear",
    "home": "home",
    "home & kitchen": "home",
    "kitchen": "kitchen",
    "kitchen appliances": "kitchen",
    "wearable": "wearables",
    "wearables": "wearables",
    "smartwatch": "wearables",
    "smartwatches": "wearables",
}

# Promotional phrases commonly injected by marketplace sellers.
# Ordered longest-first so compound phrases are stripped cleanly.
PROMO_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\|\s*original\s*\|\s*sealed\s*pack\b", re.I),
    re.compile(r"\boriginal\s*\|\s*sealed\s*pack\b", re.I),
    re.compile(r"\b100\s*%\s*(?:genuine|original|authentic)\b", re.I),
    re.compile(r"\basli\s+product\s*,?\s*sealed\b", re.I),
    re.compile(r"\basli\s+product\b", re.I),
    re.compile(r"\bsealed\s+pack\b", re.I),
    re.compile(r"\[\s*bill\s*\+?\s*warranty\s*\]", re.I),
    re.compile(r"\bbill\s*\+\s*warranty\b", re.I),
    re.compile(r"\bgst\s+bill\b", re.I),
    re.compile(r"\bwith\s+\d+\s*(?:year|yr|month|mo)s?\s*warranty\b", re.I),
    re.compile(r"\b\d+\s*(?:year|yr|month|mo)s?\s*warranty\b", re.I),
    re.compile(r"\(\s*latest\s+20\d{2}\s+model\s*\)", re.I),
    re.compile(r"\blatest\s+20\d{2}\s+model\b", re.I),
    re.compile(r"\bnew\s+20\d{2}\s+model\b", re.I),
    re.compile(r"\bfast\s+delivery\b", re.I),
    re.compile(r"\bfree\s+delivery\b", re.I),
    re.compile(r"\bexpress\s+delivery\b", re.I),
    re.compile(r"\bbest\s+price\b", re.I),
    re.compile(r"\blowest\s+price\b", re.I),
    re.compile(r"\bhot\s+deal\b", re.I),
    re.compile(r"\bmega\s+sale\b", re.I),
    re.compile(r"\blimited\s+(?:time\s+)?offer\b", re.I),
    re.compile(r"\bauthentic\s+product\b", re.I),
    re.compile(r"\bgenuine\s+product\b", re.I),
    re.compile(r"\bgenuine\b", re.I),
    re.compile(r"\boriginal\b", re.I),
    re.compile(r"\bsealed\b", re.I),
    re.compile(r"\bofficial\s+warranty\b", re.I),
]

# Patterns for non-ASCII emoji / decorative symbols
_DECORATIVE_RE = re.compile(r"[^\x20-\x7E]+")


def clean_unicode(text: str) -> str:
    """Normalize unicode characters and remove decorative emojis/symbols."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = _DECORATIVE_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_brand(brand: str) -> str:
    """Normalize brand string into canonical lowercase token."""
    cleaned = clean_unicode(brand).lower()
    cleaned = re.sub(r"[^a-z0-9\s&+-]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_category(category: str) -> str:
    """Map category string into canonical compatible category label."""
    cleaned = clean_unicode(category).lower()
    cleaned = re.sub(r"[^a-z0-9\s&]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return CATEGORY_SYNONYMS.get(cleaned, cleaned.replace(" ", "_"))


def build_brand_typo_map(brands: Iterable[str]) -> dict[str, str]:
    """Build a conservative mapping from close brand typos to canonical brands.

    Handles single extra/missing/transposed character typos observed in
    marketplace titles (e.g., ``nexaa -> nexa``, ``treklinea -> trekline``).
    """
    canonical = sorted({normalize_brand(b) for b in brands if normalize_brand(b)})
    brand_set = set(canonical)
    # Candidate typo suffixes won't collide with real brand names
    typo_map: dict[str, str] = {}
    for b in canonical:
        # Single-word brands with trailing doubled letter or stray vowel
        if " " not in b and len(b) >= 4:
            typo_map[f"{b}a"] = b
            if f"{b}{b[-1]}" not in brand_set:
                typo_map[f"{b}{b[-1]}"] = b
    return typo_map


def correct_brand_typos_in_text(
    tokens: list[str],
    canonical_brands: set[str],
    brand_typo_map: dict[str, str] | None = None,
) -> list[str]:
    """Correct brand spelling errors inside tokenized title text."""
    single_word_brands = [b for b in canonical_brands if " " not in b and len(b) >= 4]
    out: list[str] = []
    for tok in tokens:
        if tok in canonical_brands:
            out.append(tok)
            continue
        if brand_typo_map and tok in brand_typo_map:
            out.append(brand_typo_map[tok])
            continue
        # Fuzzy check only for reasonably long alphabetic tokens that aren't digits
        replaced = tok
        if tok.isalpha() and len(tok) >= 5:
            best_brand = None
            best_score = 0.0
            for b in single_word_brands:
                if abs(len(tok) - len(b)) > 1:
                    continue
                if tok[0] != b[0]:
                    continue
                score = fuzz.ratio(tok, b)
                if score >= 88.0 and score > best_score:
                    best_score = score
                    best_brand = b
            if best_brand is not None:
                replaced = best_brand
        out.append(replaced)
    return out


def strip_promotional_phrases(text: str) -> str:
    """Remove promotional noise phrases without disturbing product attributes."""
    cleaned = clean_unicode(text)
    for pat in PROMO_PATTERNS:
        cleaned = pat.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_units(text: str) -> str:
    """Standardize units (W, mAh, L, ml, mm, UK sizes, RAM/storage combos)."""
    t = text.lower()
    # Memory combos: "6GB RAM, 128GB Storage", "6gb + 128gb", "6GB/128GB", "6GB 128GB"
    t = re.sub(
        r"\b(\d+)\s*gb\s*(?:ram)?\s*[,/+&\- ]+\s*(\d+)\s*(gb|tb)\s*(?:storage|rom)?\b",
        r" \1gb \2\3 ",
        t,
    )
    # Wattage: "750 Watt" / "750 watts" / "750 W" -> "750w"
    t = re.sub(r"\b(\d+(?:\.\d+)?)\s*(?:watts?|w)\b", r"\1w", t)
    # Battery capacity: "20000 mAh" / "20,000 mAh" -> "20000mah"
    t = re.sub(
        r"\b(\d{1,2}),(\d{3})\s*mah\b",
        lambda m: f"{m.group(1)}{m.group(2)}mah",
        t,
    )
    t = re.sub(r"\b(\d+)\s*mah\b", r"\1mah", t)
    # Milliliters: "750 ml" -> "750ml"
    t = re.sub(r"\b(\d+(?:\.\d+)?)\s*ml\b", r"\1ml", t)
    # Liters: "1.8 L" / "1.8 Litres" / "1L" -> "1.8l" / "1l"
    t = re.sub(r"\b(\d+(?:\.\d+)?)\s*(?:liters?|litres?|ltrs?|ltr|l)\b", r"\1l", t)
    # Millimeters: "45 mm" -> "45mm"
    t = re.sub(r"\b(\d+(?:\.\d+)?)\s*mm\b", r"\1mm", t)
    # UK shoe sizes: "Size UK 10" / "UK 10" / "UK-10" -> "uk10"
    t = re.sub(r"\b(?:size\s+)?uk[\s\-]*(\d+(?:\.\d+)?)\b", r"uk\1", t)
    # Screen sizes: "43 inch" / "43-inch" / '43"' -> "43inch"
    t = re.sub(r"\b(\d{2,3})\s*(?:inch(?:es)?|in|\")\b", r"\1inch", t)
    # Pack phrasing standardization (before punctuation stripping)
    t = re.sub(r"\bcombo\s+set\s+of\s+(\d+)\b", r"packof\1", t)
    t = re.sub(r"\bpack\s+of\s+(\d+)\b", r"packof\1", t)
    t = re.sub(r"\bset\s+of\s+(\d+)\b", r"packof\1", t)
    return re.sub(r"\s+", " ", t).strip()


def normalize_text(
    text: str,
    canonical_brands: set[str] | None = None,
    brand_typo_map: dict[str, str] | None = None,
) -> str:
    """Full normalization pipeline returning clean, canonicalized text."""
    if not text:
        return ""
    t = strip_promotional_phrases(text)
    t = normalize_units(t)
    # Keep decimals inside numbers (e.g. 1.8l) while stripping punctuation separators
    t = re.sub(r"(?<!\d)[.,]|[.,](?!\d)", " ", t)
    t = re.sub(r"[|()\[\]{}:;!?/\\+~`\"'@#$%^&*_=<>]+", " ", t)
    t = re.sub(r"\s+-\s+|^-+|-+$", " ", t)
    t = re.sub(r"-", " ", t)
    tokens = [tok for tok in t.split() if tok]
    tokens = [TYPO_MAP.get(tok, tok) for tok in tokens]
    if canonical_brands:
        tokens = correct_brand_typos_in_text(tokens, canonical_brands, brand_typo_map)
    return " ".join(tokens)


def normalize_listing_fields(
    title: str,
    details: str,
    brand: str,
    category: str,
    canonical_brands: set[str] | None = None,
    brand_typo_map: dict[str, str] | None = None,
) -> dict[str, str]:
    """Normalize all relevant fields for a single marketplace listing."""
    norm_brand = normalize_brand(brand)
    norm_cat = normalize_category(category)
    raw_title = clean_unicode(title)
    raw_details = clean_unicode(details)
    combined_raw = f"{raw_title} {raw_details}".strip()
    norm_title = normalize_text(raw_title, canonical_brands, brand_typo_map)
    norm_details = normalize_text(raw_details, canonical_brands, brand_typo_map)
    norm_combined = f"{norm_title} {norm_details}".strip()
    return {
        "raw_title": raw_title,
        "raw_details": raw_details,
        "raw_combined": combined_raw,
        "norm_brand": norm_brand,
        "norm_category": norm_cat,
        "norm_title": norm_title,
        "norm_details": norm_details,
        "norm_combined": norm_combined,
    }
