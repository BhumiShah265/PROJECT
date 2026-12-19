"""Structured product attribute extraction for marketplace listings."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# Multi-word colors MUST be checked before single-word colors.
# Tuple format: (regex_phrase, canonical_color, alias_kind)
# alias_kind: "canonical" | "exact_synonym" | "shade_synonym"
COLOR_RULES: list[tuple[str, str, str]] = [
    ("midnight black", "black", "exact_synonym"),
    ("matte black", "black", "exact_synonym"),
    ("jet black", "black", "exact_synonym"),
    ("ocean blue", "blue", "exact_synonym"),
    ("navy blue", "navy", "exact_synonym"),
    ("sky blue", "light_blue", "shade_synonym"),
    ("light blue", "light_blue", "canonical"),
    ("rose gold", "pink_gold", "exact_synonym"),
    ("pink gold", "pink_gold", "canonical"),
    ("mint green", "green", "shade_synonym"),
    ("space grey", "grey", "exact_synonym"),
    ("space gray", "grey", "exact_synonym"),
    ("dark grey", "grey", "exact_synonym"),
    ("dark gray", "grey", "exact_synonym"),
    ("graphite", "graphite", "canonical"),
    ("lavender", "lavender", "canonical"),
    ("transparent", "transparent", "canonical"),
    ("silver", "silver", "canonical"),
    ("maroon", "maroon", "canonical"),
    ("indigo", "indigo", "canonical"),
    ("olive", "olive", "canonical"),
    ("black", "black", "canonical"),
    ("white", "white", "canonical"),
    ("green", "green", "canonical"),
    ("grey", "grey", "canonical"),
    ("gray", "grey", "exact_synonym"),
    ("navy", "navy", "canonical"),
    ("blue", "blue", "canonical"),
    ("pink", "pink", "canonical"),
    ("gold", "gold", "canonical"),
    ("teal", "teal", "canonical"),
    ("red", "red", "canonical"),
    ("yellow", "yellow", "canonical"),
    ("orange", "orange", "canonical"),
    ("purple", "purple", "canonical"),
    ("brown", "brown", "canonical"),
    ("beige", "beige", "canonical"),
]

_COMPILED_COLOR_RULES = [
    (re.compile(rf"\b{re.escape(phrase)}\b", re.I), phrase, canon, kind)
    for phrase, canon, kind in COLOR_RULES
]

# Condition rules (checked on raw text AFTER promotional phrases are stripped)
CONDITION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:certified\s+)?renewed\b", re.I), "renewed"),
    (re.compile(r"\brefurbished\b", re.I), "renewed"),
    (re.compile(r"\bpre[\s\-]*owned\b", re.I), "used"),
    (re.compile(r"\bsecond[\s\-]*hand\b", re.I), "used"),
    (re.compile(r"\bopen[\s\-]*box\b", re.I), "open_box"),
    (re.compile(r"\bused\b", re.I), "used"),
]

# Product type cues (checked longest-first)
PRODUCT_TYPE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bsilicone\s+case\b|\bphone\s+case\b|\bback\s+cover\b|\bcase\b", re.I), "case"),
    (re.compile(r"\bwireless\s+earbuds\b|\bearbuds\b", re.I), "earbuds"),
    (re.compile(r"\bbluetooth\s+headphones\b|\bheadphones\b", re.I), "headphones"),
    (re.compile(r"\bfitness\s+band\b", re.I), "fitness_band"),
    (re.compile(r"\bsmartwatch\b|\bsmart\s+watch\b", re.I), "smartwatch"),
    (re.compile(r"\bpower\s+bank\b", re.I), "power_bank"),
    (re.compile(r"\bwireless\s+mouse\b|\bmouse\b", re.I), "mouse"),
    (re.compile(r"\bwifi\s+led\s+bulb\b|\bled\s+bulb\b|\bbulb\b", re.I), "led_bulb"),
    (re.compile(r"\bled\s+tv\b|\bsmart\s+tv\b|\btv\b", re.I), "tv"),
    (re.compile(r"\blaptop\s+backpack\b|\bbackpack\b", re.I), "backpack"),
    (re.compile(r"\brunning\s+shoe\b", re.I), "running_shoe"),
    (re.compile(r"\binsulated\s+water\s+bottle\b|\bwater\s+bottle\b|\bbottle\b", re.I), "water_bottle"),
    (re.compile(r"\bbedsheet\b", re.I), "bedsheet"),
    (re.compile(r"\bmixer\s+grinder\b", re.I), "mixer_grinder"),
    (re.compile(r"\binduction\s+cooktop\b", re.I), "induction_cooktop"),
    (re.compile(r"\belectric\s+kettle\b|\bkettle\b", re.I), "electric_kettle"),
    (re.compile(r"\bair\s+fryer\b", re.I), "air_fryer"),
    (re.compile(r"\b5g\s+smartphone\b|\bsmartphone\b|\bmobile\s+phone\b", re.I), "smartphone"),
]

# Generic descriptor tokens removed when isolating model signature
GENERIC_MODEL_TOKENS: set[str] = {
    "5g", "4g", "smartphone", "mobile", "phone",
    "wireless", "earbuds", "bluetooth", "headphones",
    "fitness", "band", "smartwatch", "smart", "watch",
    "power", "bank", "mouse", "wifi", "led", "bulb", "tv",
    "laptop", "backpack", "bag",
    "running", "shoe", "for", "men", "women", "kids", "unisex",
    "insulated", "water", "bottle",
    "bedsheet", "with", "pillow", "cover", "sheet",
    "mixer", "grinder", "jar", "jars",
    "induction", "cooktop", "electric", "kettle",
    "air", "fryer",
    "silicone", "case", "compatible", "transparent", "shockproof",
    "ram", "storage", "rom", "size", "pack", "combo", "set", "of",
    "renewed", "certified", "refurbished", "used", "open", "box", "pre", "owned",
    "and", "the", "in", "by", "edition", "new",
    "king", "double", "queen", "single",
    "color", "colour", "steel",  # material descriptor varies across kettle titles
}

# Preserve "steel" ONLY when it is the brand's model word (e.g. Hydra water bottle)
_MATERIAL_ONLY_FOR_TYPES: set[str] = {"electric_kettle", "mixer_grinder", "induction_cooktop", "air_fryer"}

# Regexes for structured slots (applied on normalized text)
_MEM_PAIR_RE = re.compile(r"\b(\d+)\s*gb\s+(\d+\s*(?:gb|tb))\b", re.I)
_RAM_ALONE_RE = re.compile(r"\b(2|3|4|6|8|12|16|24|32)\s*gb\s+ram\b", re.I)
_STORAGE_ALONE_RE = re.compile(r"\b(32|64|128|256|512)\s*gb\s+(?:storage|rom)\b|\b([12])\s*tb\s*(?:storage|rom)?\b", re.I)
_WATT_RE = re.compile(r"\b(\d+(?:\.\d+)?)w\b", re.I)
_MAH_RE = re.compile(r"\b(\d+)mah\b", re.I)
_VOL_L_RE = re.compile(r"\b(\d+(?:\.\d+)?)l\b", re.I)
_VOL_ML_RE = re.compile(r"\b(\d+(?:\.\d+)?)ml\b", re.I)
_DIAL_MM_RE = re.compile(r"\b(\d+(?:\.\d+)?)mm\b", re.I)
_UK_SIZE_RE = re.compile(r"\buk(\d+(?:\.\d+)?)\b", re.I)
_BED_SIZE_RE = re.compile(r"\b(single|double|queen|king)\b", re.I)
_PACK_TOKEN_RE = re.compile(r"\bpackof(\d+)\b", re.I)
_PACK_FALLBACK_RE = re.compile(r"\b(\d+)\s*pack\b|\bpack\s*[-:]?\s*(\d+)\b", re.I)
_COMPAT_RE = re.compile(r"\bcompatible\s+with\s+([a-z0-9\s]+?)(?:\s+(?:transparent|shockproof|silicone|cover|case|black|white|clear)|\s*$)", re.I)


@dataclass
class ProductAttributes:
    """Extracted structured attributes for a single listing."""

    brand: str = ""
    category: str = ""
    product_type: str | None = None
    model: str | None = None
    ram: str | None = None
    storage: str | None = None
    color: str | None = None
    raw_color: str | None = None
    color_alias_kind: str | None = None
    size: str | None = None
    capacity: str | None = None
    capacity_display: str | None = None
    condition: str | None = None  # "renewed", "used", "open_box", or None (standard)
    wattage: str | None = None
    pack_qty: int | None = None  # explicit >=2 or None (unspecified/single)
    compatible_with: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-friendly dictionary of core attributes."""
        return {
            "brand": self.brand,
            "category": self.category,
            "product_type": self.product_type,
            "model": self.model,
            "ram": self.ram,
            "storage": self.storage,
            "color": self.color,
            "raw_color": self.raw_color,
            "color_alias_kind": self.color_alias_kind,
            "size": self.size,
            "capacity": self.capacity,
            "condition": self.condition or "standard (unspecified)",
            "wattage": self.wattage,
            "pack_qty": self.pack_qty if self.pack_qty is not None else "1 (unspecified)",
            "compatible_with": self.compatible_with,
        }

    def format_summary(self) -> str:
        """Compact human-readable attribute summary for tables and UI."""
        parts: list[str] = []
        if self.model:
            parts.append(f"model={self.model}")
        if self.compatible_with:
            parts.append(f"compat={self.compatible_with}")
        if self.ram:
            parts.append(f"ram={self.ram}")
        if self.storage:
            parts.append(f"storage={self.storage}")
        if self.color:
            col = f"{self.color}"
            if self.color_alias_kind in {"exact_synonym", "shade_synonym"} and self.raw_color:
                col += f" ({self.raw_color})"
            parts.append(f"color={col}")
        if self.size:
            parts.append(f"size={self.size}")
        if self.capacity_display:
            parts.append(f"cap={self.capacity_display}")
        if self.wattage:
            parts.append(f"watt={self.wattage}")
        if self.condition:
            parts.append(f"cond={self.condition}")
        if self.pack_qty is not None:
            parts.append(f"pack={self.pack_qty}")
        return ", ".join(parts) if parts else "none extracted"


def _extract_color(text: str) -> tuple[str | None, str | None, str | None]:
    for pat, raw_phrase, canon, kind in _COMPILED_COLOR_RULES:
        if pat.search(text):
            return canon, raw_phrase, kind
    return None, None, None


def _extract_condition(norm_text: str) -> str | None:
    for pat, cond in CONDITION_PATTERNS:
        if pat.search(norm_text):
            return cond
    return None


def _extract_product_type(norm_text: str) -> str | None:
    for pat, ptype in PRODUCT_TYPE_PATTERNS:
        if pat.search(norm_text):
            return ptype
    return None


def _extract_capacity(norm_text: str) -> tuple[str | None, str | None]:
    """Return (canonical_key, display_value) for battery or liquid/volume capacity."""
    m = _MAH_RE.search(norm_text)
    if m:
        val = int(m.group(1))
        return f"{val}mah", f"{val}mAh"
    m_ml = _VOL_ML_RE.search(norm_text)
    if m_ml:
        val = float(m_ml.group(1))
        disp = f"{int(val)}ml" if val.is_integer() else f"{val}ml"
        key = f"{int(round(val))}ml"
        return key, disp
    m_l = _VOL_L_RE.search(norm_text)
    if m_l:
        val = float(m_l.group(1))
        ml = int(round(val * 1000))
        disp = f"{int(val)}L" if val.is_integer() else f"{val}L"
        return f"{ml}ml", disp
    return None, None


def _extract_size(norm_text: str, product_type: str | None) -> str | None:
    m = _UK_SIZE_RE.search(norm_text)
    if m:
        val = m.group(1)
        return f"uk{val}"
    m = _DIAL_MM_RE.search(norm_text)
    if m:
        return f"{m.group(1)}mm"
    if product_type == "bedsheet" or "bedsheet" in norm_text or "pillow" in norm_text:
        m = _BED_SIZE_RE.search(norm_text)
        if m:
            return m.group(1).lower()
    return None


def _extract_pack_qty(norm_text: str) -> int | None:
    m = _PACK_TOKEN_RE.search(norm_text)
    if m:
        qty = int(m.group(1))
        return qty if qty >= 2 else None
    # Guard against "2 pillow covers" or "3 jars"
    m2 = _PACK_FALLBACK_RE.search(norm_text)
    if m2:
        qty = int(m2.group(1) or m2.group(2))
        return qty if qty >= 2 else None
    return None


def _extract_memory(norm_title: str, norm_combined: str) -> tuple[str | None, str | None]:
    # Prefer normalized pair (e.g. "6gb 128gb")
    m = _MEM_PAIR_RE.search(norm_combined)
    if m:
        ram = f"{m.group(1)}gb".lower()
        storage = re.sub(r"\s+", "", m.group(2)).lower()
        return ram, storage
    ram = None
    storage = None
    mr = _RAM_ALONE_RE.search(norm_combined)
    if mr:
        ram = f"{mr.group(1)}gb".lower()
    ms = _STORAGE_ALONE_RE.search(norm_combined)
    if ms:
        storage = f"{ms.group(1)}gb".lower() if ms.group(1) else f"{ms.group(2)}tb".lower()
    return ram, storage


def _extract_compatible_with(norm_title: str) -> str | None:
    m = _COMPAT_RE.search(norm_title)
    if not m:
        return None
    target = re.sub(r"\s+", " ", m.group(1)).strip()
    return target or None


def _extract_model(
    norm_title: str,
    brand: str,
    product_type: str | None,
    raw_color: str | None,
    compatible_with: str | None,
) -> str | None:
    """Isolate distinguishing model/series signature from normalized title."""
    if compatible_with:
        # For accessories like silicone cases, the product line is type + target device
        return compatible_with

    t = norm_title.lower()
    # Remove known structured spec spans first
    t = _MEM_PAIR_RE.sub(" ", t)
    t = _RAM_ALONE_RE.sub(" ", t)
    t = _STORAGE_ALONE_RE.sub(" ", t)
    t = _WATT_RE.sub(" ", t)
    t = _MAH_RE.sub(" ", t)
    t = _VOL_L_RE.sub(" ", t)
    t = _VOL_ML_RE.sub(" ", t)
    t = _DIAL_MM_RE.sub(" ", t)
    t = _UK_SIZE_RE.sub(" ", t)
    t = _PACK_TOKEN_RE.sub(" ", t)
    t = _PACK_FALLBACK_RE.sub(" ", t)
    # Remove multi-word or single-word color phrase
    if raw_color:
        t = re.sub(rf"\b{re.escape(raw_color)}\b", " ", t, flags=re.I)
    for pat, _, _, _ in _COMPILED_COLOR_RULES:
        t = pat.sub(" ", t)
    # Remove brand tokens
    for btok in brand.split():
        if btok:
            t = re.sub(rf"\b{re.escape(btok)}\b", " ", t, flags=re.I)
    # Remove standalone "2" only when next to "pillow"
    t = re.sub(r"\b\d+\s+pillow\b", " ", t)
    t = re.sub(r"\b\d+\s+jar\b", " ", t)

    keep: list[str] = []
    for tok in t.split():
        if tok in GENERIC_MODEL_TOKENS:
            # Keep "steel" when it names a product line (e.g., Hydra Steel bottle)
            if tok == "steel" and product_type not in _MATERIAL_ONLY_FOR_TYPES:
                keep.append(tok)
            continue
        if re.fullmatch(r"packof\d+", tok):
            continue
        keep.append(tok)

    if not keep:
        return None
    # Deduplicate while preserving order
    seen: set[str] = set()
    ordered = []
    for tok in keep:
        if tok not in seen:
            seen.add(tok)
            ordered.append(tok)
    return " ".join(ordered)


def extract_attributes(norm_fields: dict[str, str]) -> ProductAttributes:
    """Extract all structured attributes from normalized listing fields."""
    norm_title = norm_fields["norm_title"]
    norm_details = norm_fields["norm_details"]
    norm_combined = norm_fields["norm_combined"]
    brand = norm_fields["norm_brand"]
    category = norm_fields["norm_category"]

    product_type = _extract_product_type(norm_title) or _extract_product_type(norm_combined)
    condition = _extract_condition(norm_combined)
    color, raw_color, color_alias_kind = _extract_color(norm_combined)
    ram, storage = _extract_memory(norm_title, norm_combined)
    watt_m = _WATT_RE.search(norm_combined)
    wattage = f"{watt_m.group(1)}w" if watt_m else None
    capacity, capacity_display = _extract_capacity(norm_combined)
    size = _extract_size(norm_combined, product_type)
    pack_qty = _extract_pack_qty(norm_combined)
    compatible_with = _extract_compatible_with(norm_title)

    model = _extract_model(
        norm_title=norm_title,
        brand=brand,
        product_type=product_type,
        raw_color=raw_color,
        compatible_with=compatible_with,
    )

    return ProductAttributes(
        brand=brand,
        category=category,
        product_type=product_type,
        model=model,
        ram=ram,
        storage=storage,
        color=color,
        raw_color=raw_color,
        color_alias_kind=color_alias_kind,
        size=size,
        capacity=capacity,
        capacity_display=capacity_display,
        condition=condition,
        wattage=wattage,
        pack_qty=pack_qty,
        compatible_with=compatible_with,
    )
