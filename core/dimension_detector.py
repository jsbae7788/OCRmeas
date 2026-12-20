from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import math
import re
import threading
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .device_manager import DeviceInfo, prepare_cuda_dll_paths, resolve_compute_device
from .document_loader import DrawingDocument, LoadedPage
from .models import BBox, DetectionSettings, DimensionItem


# ---------------------------------------------------------------------------
# Engineering Drawing Dimension / Tap / Depth / R / C / GD&T Regex Definitions
# ---------------------------------------------------------------------------

_DATE_PATTERN = re.compile(r"^\d{2,4}\s*[-./]\s*\d{1,2}\s*[-./]\s*\d{1,4}$")
_MMDD_DATE_PATTERN = re.compile(r"^0[1-9]\.[0-3]\d$|^1[0-2]\.[0-3]\d$")  # e.g. 05.19, 12.05
_SCALE_PATTERN = re.compile(r"^(?:SCALE\s*)?\d+\s*:\s*\d+$", re.IGNORECASE)
_PURE_NUMBER_PATTERN = re.compile(r"^[+-]?\d+(?:\.\d+)?$|^[+-]?\.\d+$")
_LONG_ID_PATTERN = re.compile(r"^\d{5,}$")
_YEAR_PATTERN = re.compile(r"^(?:19|20)\d{2}$")

# Non-dimension Korean/English note, security notice, stamp, revision table, and spec blacklist
_BLACKLIST_RE = re.compile(
    r"주기|추기|참조|참죄|접조|월조|보안|안준수|준수|배포|자료|목적|사용할|인가|열람|접근|"
    r"비밀|밀자료|관리되어야|보호\s*피막|보호미약|표면\s*처리|전처리|하도\s*도장|하도도|상도\s*도장|"
    r"도장\s*두께|도장\s*색상|표면\s*거칠기|거칠기|날카로운|모서리\s*제거|모서리\s*저거|주조\s*공차|추조\s*공차|추스차|"
    r"달리\s*규제|단리균저|검정\s*기준|판정\s*기준|검사\s*절차|민감도|인감도|"
    r"접\s*수|출\s*도|제작용|디앤에이|지엔티|\(주\)|주식회사|방사선|검사\s*부|"
    r"수정\s*내용|수정자|승인자|도\s*번|"
    r"\bMIL[\-\s]|M[\-\s]DTL|ML[\-\s]D|DOD[\-\s]|FED[\-\s]STD|PED[\-\s]8TD|AMS[\-\s]STD|SAE[\-\s]AMS|"
    r"ASTM|A5TM|KS\s*B\s*\d|TYPE\s*[I1V]|CLASS\s*\d|GRADE\s*[A-Z]|MILS?\b|CT\d+|SCALE\b|PART\s*NO|DWG\s*NO|DATE\s*:",
    re.IGNORECASE,
)

# Numbered prose note lines such as "1. 본 자료는...", "2. 방사선...", "가. 표면처리..."
_NUMBERED_NOTE_RE = re.compile(r"^\s*(?:\d{1,2}|[가-하])\s*\.\s*[가-힣A-Za-z]{2,}")

# Standalone count/hole description lines with no primary dimension (e.g. "관통불가, 14개소", "맞은편 포함 8개소", "2개소")
_COUNT_ONLY_LINE_RE = re.compile(
    r"^(?:관통\s*불가|관통|맞은편\s*포함|구멍\s*관통|구명\s*관통|구성\s*관통|등간격|양면|대칭|각|총|공통|[,\s.])*"
    r"\d{1,3}\s*(?:개소|제스|제소|개)\s*$",
    re.IGNORECASE,
)

# Anchors for spatial exclusion zones
_STAMP_ANCHOR_RE = re.compile(r"접\s*수|출\s*도|제작용|디앤에이|지엔티|\(주\)", re.IGNORECASE)
_NOTE_HEADER_RE = re.compile(r"^\s*주\s*기\s*$|^\s*NOTES?\s*$", re.IGNORECASE)
_NOTE_BODY_RE = re.compile(
    r"보호\s*피막|표면\s*처리|하도\s*도장|상도\s*도장|방사선\s*검사|달리\s*규제|주조\s*공차|추조\s*공차|"
    r"MIL[\-\s]|M[\-\s]DTL|DOD[\-\s]|FED[\-\s]STD|AMS[\-\s]STD|SAE[\-\s]AMS|ASTM|KS\s*B\s*\d|보안|준수|배포\s*자료",
    re.IGNORECASE,
)
_REV_HEADER_RE = re.compile(r"수정\s*내용|수정자|승인자", re.IGNORECASE)
_DWG_NO_RE = re.compile(r"도\s*번|[0-9]{4,}[A-Z]{1,3}[0-9]{2,}|[A-Z]{2,}\d{5,}")

_OPT_SUFFIX = r"(?:\s*(?:MAX\.?|MIN\.?|TYP\.?|REF\.?|THRU|관통|이하|이상))?"
_OPT_COUNT = r"(?:\d+\s*[-xX×]\s*)?"
_NUM = r"(?:\d+(?:\.\d+)?|\.\d+)"
_OPT_TOL = rf"(?:\s*[±+\-]\s*{_NUM})?"

# 1) TAP (Thread) patterns
_TAP_METRIC_RE = re.compile(
    rf"(?<![A-Za-z0-9]){_OPT_COUNT}[Mm]\s*\d+(?:\.\d+)?"
    rf"(?:\s*(?:[*xX×]|-?[Pp])\s*\d+(?:\.\d+)?)?"
    rf"(?:\s*[-]\s*\d[A-Za-z])?"
    rf"(?:\s*(?:TAP|THRU|관통))?(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_TAP_PIPE_RE = re.compile(
    rf"(?<![A-Za-z0-9]){_OPT_COUNT}(?:PT|PF|PS|Rc|Rp|NPT|BSP|G)\s*\d+(?:/\d+)?(?:\.\d+)?"
    rf"(?:\s*(?:TAP|THRU|관통))?(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_TAP_INCH_RE = re.compile(
    rf"(?<![A-Za-z0-9]){_OPT_COUNT}(?:\d+/\d+|#\d+)\s*-\s*\d+\s*(?:UNC|UNF|UNEF|UN)"
    rf"(?:\s*(?:TAP|THRU|관통))?(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_TAP_WORD_RE = re.compile(
    rf"(?<![A-Za-z0-9]){_OPT_COUNT}[Mm]?\d+(?:\.\d+)?\s*TAP(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# 2) TAP DEPTH / DRILL DEPTH patterns
_DEPTH_EXPLICIT_RE = re.compile(
    rf"(?<![A-Za-z0-9])(?:D\.?P\.?|DEEP|DEPTH|깊이|↓|↧)\s*[:.=]?\s*{_NUM}{_OPT_TOL}{_OPT_SUFFIX}(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_DEPTH_EQ_RE = re.compile(
    rf"(?<![A-Za-z0-9])[DLT]\s*=\s*{_NUM}{_OPT_TOL}{_OPT_SUFFIX}(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_DEPTH_AFTER_HOLE_RE = re.compile(
    rf"(?<![A-Za-z0-9])(?:D\.?P\.?|DEEP|DEPTH|깊이|↓|↧|[DLVT])\s*[:.=]?\s*{_NUM}{_OPT_TOL}{_OPT_SUFFIX}(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# 3) R-value (Radius / Fillet) patterns
_R_VALUE_RE = re.compile(
    rf"(?<![A-Za-z0-9]){_OPT_COUNT}(?:SR|CR|R)\s*{_NUM}"
    rf"(?:\s*[~]\s*R?{_NUM})?{_OPT_TOL}{_OPT_SUFFIX}(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# 4) C-value (Chamfer) patterns
_C_VALUE_RE = re.compile(
    rf"(?<![A-Za-z0-9]){_OPT_COUNT}(?:CHAM\.?|CH|C)\s*{_NUM}"
    rf"(?:\s*[xX×]\s*\d+(?:\.\d+)?\s*[°º]?)?"
    rf"(?:\s*[~]\s*C?{_NUM})?{_OPT_TOL}{_OPT_SUFFIX}(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_CHAMFER_45_RE = re.compile(
    rf"(?<![A-Za-z0-9]){_OPT_COUNT}{_NUM}\s*[xX×]\s*45\s*[°º]?(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# 5) GD&T tolerance cell text patterns:
#    - Position / MMC: "Ø0.2Ⓜ", "φ0.2M", "Ø0.2@", "0.2M", "④φ0.2@", "00.2@"
#    - Framed with pipe divider: "{1|0.28", "|0.2|B", "⊥|0.2|B", "1|0.2|A", "L|0.05|B"
_GDT_MMC_RE = re.compile(
    r"^[④⊕⌖◎○∥⊥∠↗—\-]?\s*(?:[ØΦøφ¤Θ0])?\s*(0\.\d{1,3})\s*(?:[ⓂⓁⓈ@M]|(?:\(M\)))\s*$"
)
_GDT_PIPE_RE = re.compile(
    r"^[\[{(\|]?\s*[⊥∥∠◎⌖○—1LlI+]?\s*\|\s*(?:[ØΦøφ0])?\s*(0\.\d{1,2})\s*(?:\|?\s*[A-Za-z0-9])?\s*[\]})\|]?$"
)
# Also catch OCR misread of "[⊥|0.2|B]" where "B" merges into "0.28" -> "{1|0.28"
_GDT_PIPE_MERGED_DATUM_RE = re.compile(
    r"^[\[{(\|]?\s*[⊥∥∠◎⌖○—1LlI+]\s*\|\s*(0\.\d)[8B]\s*$"
)

# 6) Diameter / Hole callout (ISO fit tolerance must not steal a following DP12)
_HOLE_DIA_RE = re.compile(
    rf"(?<![A-Za-z0-9]){_OPT_COUNT}[ØΦøφ¤Θ]\s*{_NUM}"
    rf"(?:(?!\s*(?:D\.?P\.?|DEEP|DEPTH|TAP|THRU))[ ]*(?:JS|js|[A-Za-z])\d{{1,2}})?"
    rf"{_OPT_TOL}{_OPT_SUFFIX}(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# 7) Leading dimension + Korean hole/machining/count suffix:
#    e.g. "50.0, 2개소", "90° 등간격 4개소", "10.5관,16개소", "10.5관론",
#         "030.00%,2개소", "030.00.2기소", "11.0관통,", "15.0%자리파기"
_DIM_LEADING_MACHINING_RE = re.compile(
    r"^\s*([ØΦøφ$0]?\s*\d+(?:\.\d+)?(?:\s*[±+\-]\s*\d+(?:\.\d+)?)?\s*[°º]?)"
    r"(?:\s*[.%+\-/\d]{0,5}?)"
    r"(?:[,.\s]*)"
    r"(?:관통\s*불가|관통|관론|관(?=[,\s\d]|$)|자리\s*[파과]?기|카운터\s*보어|구멍|등간격|양면|대칭|맞은편|\d+\s*(?:개소|기소|제소|제스|개))",
    re.IGNORECASE,
)

# 8) Dimension with OCR-garbled stacked asymmetric tolerance:
#    e.g. "306.6.%", "306.6.2%", "0447,004N", "Ø447.00+0.10", "018.0+0.05", "$10.5+0.3"
_DIM_STACKED_TOL_RE = re.compile(
    r"^\s*([ØΦøφ$0]?\s*\d+[.,]\d{1,2})(?:\s*(?:[.%+\-/]|±|\d+[A-Za-z%]?|[A-Za-z]\d*)){1,3}\s*$"
)

# 9) General dimension (whole token)
_DIM_SYMBOL_PATTERN = re.compile(
    rf"^(?:\(?\s*"
    rf"{_OPT_COUNT}"
    rf"(?:[ØΦøφ¤ΘRrCcMmTt□◇Ss]|SR|CR|SØ|SΦ|DR|DP|CH|THK|t=)?\s*"
    rf"[±+\-]?\s*"
    rf"{_NUM}"
    rf"(?:\s*[xX×]\s*\d+(?:\.\d+)?)?"
    rf"{_OPT_TOL}"
    rf"(?:\s*[A-Za-z]{{1,2}}\d{{1,2}})?"
    rf"(?:\s*[°º'\"%])?"
    rf"{_OPT_SUFFIX}"
    rf"\s*\)?)$",
    re.IGNORECASE,
)

# Adjacent raw token merging helpers
_MERGE_PREFIX_RE = re.compile(
    r"^(?:R|SR|CR|C|CH|CHAM\.?|M|PT|PF|PS|Rc|Rp|NPT|G|DP|D\.?P\.?|DEEP|DEPTH|깊이|↓|↧|Ø|Φ|ø|φ|±|\+|-|\d+[-xX×])$",
    re.IGNORECASE,
)
_MERGE_SUFFIX_RE = re.compile(
    r"^(?:TAP|THRU|관통|MAX\.?|MIN\.?|TYP\.?|REF\.?|이하|이상|°|º|x\d+(?:\.\d+)?°?|×\d+(?:\.\d+)?°?|-\d[A-Za-z])$",
    re.IGNORECASE,
)


def normalize_dim_text(raw: str) -> str:
    text = raw.strip()
    text = text.replace("，", ",").replace("。", ".")
    text = re.sub(r"\s+", " ", text)
    return text


def _clean_ocr_diameter_prefix(txt: str) -> str:
    """Fix common OCR misreads of 'Ø' and stray bracket/exclamation marks."""
    t = txt.strip()
    # Strip stray leading/trailing brackets or exclamation artifacts: "[25.0", "90.0!", "[361.0]", "45.0]"
    t = t.strip("[]!|")
    t = t.strip()

    # Replace comma decimal in numeric engineering dimensions like "0447,00" -> "0447.00"
    if re.match(r"^[ØΦøφ$0]?\d+,\d{1,2}$", t):
        t = t.replace(",", ".")

    # "$10.5" -> "Ø10.5"
    if t.startswith("$") and len(t) >= 2 and t[1].isdigit():
        return "Ø" + t[1:]

    # "0435.0±0.4", "0447.00", "018.0", "010.50", "061.0" -> "Ø..."
    m = re.match(r"^0([1-9]\d*\.\d+(?:[±+\-]\d+(?:\.\d+)?)?)$", t)
    if m:
        return "Ø" + m.group(1)

    return t


def classify_dimension_text(text: str) -> str:
    """Classify a dimension token into '기하공차', '탭', '탭깊이', 'R값', 'C값', or '치수'."""
    t = normalize_dim_text(text)
    if _GDT_MMC_RE.match(t) or _GDT_PIPE_RE.match(t) or _GDT_PIPE_MERGED_DATUM_RE.match(t):
        return "기하공차"
    if (
        _DEPTH_EXPLICIT_RE.fullmatch(t)
        or _DEPTH_EQ_RE.fullmatch(t)
        or re.fullmatch(r"(?:D\.?P\.?|DEEP|DEPTH|깊이|↓|↧)\s*[:.=]?\s*\d.*", t, re.IGNORECASE)
    ):
        return "탭깊이"
    if (
        _TAP_METRIC_RE.fullmatch(t)
        or _TAP_PIPE_RE.fullmatch(t)
        or _TAP_INCH_RE.fullmatch(t)
        or _TAP_WORD_RE.fullmatch(t)
    ):
        return "탭"
    if _R_VALUE_RE.fullmatch(t):
        return "R값"
    if _C_VALUE_RE.fullmatch(t) or _CHAMFER_45_RE.fullmatch(t):
        return "C값"
    return "치수"


def extract_dimension_tokens(
    raw_text: str,
    include_symbols: bool = True,
    split_tap_depth: bool = True,
) -> List[Tuple[str, str, float, float]]:
    """Extract one or more (token_text, category, start_frac, end_frac) items from `raw_text`."""
    t = normalize_dim_text(raw_text)
    if not t or len(t) > 75:
        return []

    if not any(ch.isdigit() for ch in t):
        return []

    # Reject non-dimensions: notes, security text, stamps, revision headers, specs, dates, scales, counts-only
    if (
        _BLACKLIST_RE.search(t)
        or _NUMBERED_NOTE_RE.match(t)
        or _COUNT_ONLY_LINE_RE.match(t)
        or _DATE_PATTERN.match(t)
        or _MMDD_DATE_PATTERN.match(t)
        or _SCALE_PATTERN.match(t)
        or _YEAR_PATTERN.match(t)
        or _DWG_NO_RE.search(t)
    ):
        return []

    # Reject stray date fragments like "..13", ".5.13", "AK.5. 19", ":40.72-80."
    if re.match(r"^\.\.+\d|^\.\d+\.\d+|^[A-Za-z]{2}\.\d{1,2}\.\s*\d{1,2}$|^:\d", t):
        return []

    if not include_symbols:
        cleaned = _clean_ocr_diameter_prefix(t)
        if _PURE_NUMBER_PATTERN.match(cleaned) and not _LONG_ID_PATTERN.match(cleaned):
            return [(cleaned, "치수", 0.0, 1.0)]
        return []

    # Direct GD&T tolerance cell text:
    # A) MMC position/tolerance e.g. "Ø0.2Ⓜ", "φ0.2M", "Ø0.2@", "0.2M"
    gm = _GDT_MMC_RE.match(t)
    if gm:
        val = gm.group(1)
        has_dia = any(ch in t for ch in ("Ø", "Φ", "ø", "φ", "00."))
        pretty = f"{'Ø' if has_dia else ''}{val}Ⓜ"
        return [(pretty, "기하공차", 0.0, 1.0)]

    # B) Pipe-framed GD&T e.g. "{1|0.28" (OCR for [⊥|0.2|B]) or "|0.2|B"
    gp_merged = _GDT_PIPE_MERGED_DATUM_RE.match(t)
    if gp_merged:
        return [(f"⊥ {gp_merged.group(1)} B", "기하공차", 0.0, 1.0)]

    gp = _GDT_PIPE_RE.match(t)
    if gp:
        return [(gp.group(1), "기하공차", 0.0, 1.0)]

    n = len(t)
    spans: List[Tuple[int, int, str, str]] = []
    used = [False] * n

    def _claim(start: int, end: int, txt: str, cat: str) -> None:
        if any(used[start:end]):
            return
        digits_only = re.sub(r"[^\d]", "", txt)
        if (
            len(digits_only) >= 5
            and "." not in txt
            and "/" not in txt
            and "x" not in txt.lower()
            and "×" not in txt
        ):
            return
        for i in range(start, end):
            used[i] = True
        spans.append((start, end, txt.strip(), cat))

    # 1. Explicit Tap patterns
    has_tap_or_hole = False
    for regex in (_TAP_INCH_RE, _TAP_PIPE_RE, _TAP_METRIC_RE, _TAP_WORD_RE):
        for m in regex.finditer(t):
            matched = m.group(0).strip()
            if re.search(r"[Mm]\s*0\d", matched):
                continue
            _claim(m.start(), m.end(), matched, "탭")
            has_tap_or_hole = True

    # 2. Explicit Hole diameter
    for m in _HOLE_DIA_RE.finditer(t):
        _claim(m.start(), m.end(), m.group(0).strip(), "치수")
        has_tap_or_hole = True

    # 2b. Leading hole/machining dimension paired with Korean keywords (even when followed by "깊이:7.0"):
    #     e.g. "15.0%자리과기깊이:7.08" -> claims "15.0" (치수) AND step 3 claims "깊이:7.08" (탭깊이)!
    #     e.g. "10.5관,16개소", "030.00%,2개소", "030.00.2기소", "10.5관론", "50.0, 2개소", "90등간격4개소"
    ml = _DIM_LEADING_MACHINING_RE.match(t)
    if ml:
        raw_val = ml.group(1).strip()
        cleaned_val = _clean_ocr_diameter_prefix(raw_val)
        if "등간격" in t and not cleaned_val.endswith(("°", "º")):
            cleaned_val = cleaned_val + "°"
        if not _MMDD_DATE_PATTERN.match(cleaned_val):
            _claim(ml.start(1), ml.end(1), cleaned_val, "치수")
            has_tap_or_hole = True

    # 3. Depth patterns
    for m in _DEPTH_EXPLICIT_RE.finditer(t):
        _claim(m.start(), m.end(), m.group(0).strip(), "탭깊이")
    for m in _DEPTH_EQ_RE.finditer(t):
        _claim(m.start(), m.end(), m.group(0).strip(), "탭깊이")
    if has_tap_or_hole:
        for m in _DEPTH_AFTER_HOLE_RE.finditer(t):
            _claim(m.start(), m.end(), m.group(0).strip(), "탭깊이")

    # 4. R values
    for m in _R_VALUE_RE.finditer(t):
        matched = m.group(0).strip()
        if re.search(r"[Rr]\s*0\d", matched):
            continue
        _claim(m.start(), m.end(), matched, "R값")

    # 5. C values
    for m in _C_VALUE_RE.finditer(t):
        matched = m.group(0).strip()
        if re.search(r"[Cc]\s*0\d", matched):
            continue
        _claim(m.start(), m.end(), matched, "C값")
    for m in _CHAMFER_45_RE.finditer(t):
        _claim(m.start(), m.end(), m.group(0).strip(), "C값")

    if spans:
        spans.sort(key=lambda s: s[0])
        leftover = "".join(t[i] for i in range(n) if not used[i])
        leftover_en = re.sub(
            r"TAP|THRU|DRILL|C/B|CB|CSK|SPOTFACE|TYP|MAX|MIN|REF|BOTH|SIDES|EQ|SP|HEX|PITCH",
            "",
            leftover,
            flags=re.IGNORECASE,
        )
        en_words = re.findall(r"[A-Za-z]{3,}", leftover_en)
        if len(en_words) <= 1:
            if not split_tap_depth and len(spans) > 1:
                return [(t, spans[0][3], 0.0, 1.0)]

            result: List[Tuple[str, str, float, float]] = []
            for s_idx, e_idx, txt, cat in spans:
                sf = s_idx / float(n)
                ef = e_idx / float(n)
                result.append((txt, cat, sf, ef))
            return result

    # 6. Dimension with OCR-garbled stacked tolerance ("0447,004N", "306.6.%", "306.6.2%", "018.0+0.05")
    ms = _DIM_STACKED_TOL_RE.match(t)
    if ms:
        raw_head = ms.group(1).strip().replace(",", ".")
        val = _clean_ocr_diameter_prefix(raw_head)
        if not _MMDD_DATE_PATTERN.match(val):
            return [(val, "치수", 0.0, 1.0)]

    # 8. Whole-token general dimension check
    t_clean = _clean_ocr_diameter_prefix(t)
    if len(t_clean) > 22:
        return []

    digits_only = re.sub(r"[^\d]", "", t_clean)
    if _LONG_ID_PATTERN.match(t_clean) or (
        len(digits_only) >= 5 and "." not in t_clean and "±" not in t_clean
    ):
        return []

    if _PURE_NUMBER_PATTERN.match(t_clean):
        return [(t_clean, "치수", 0.0, 1.0)]

    compact = t_clean.replace(" ", "")
    if _DIM_SYMBOL_PATTERN.match(t_clean) or _DIM_SYMBOL_PATTERN.match(compact):
        return [(t_clean, classify_dimension_text(t_clean), 0.0, 1.0)]

    # Tolerance pairs like "+0.05/-0.02" or "12.5/12.3"
    if "/" in compact:
        parts = compact.split("/")
        if len(parts) == 2 and all(_PURE_NUMBER_PATTERN.match(p) for p in parts):
            return [(t_clean, "치수", 0.0, 1.0)]

    return []


def is_dimension_text(text: str, include_symbols: bool = True) -> bool:
    """Return True if `text` is or contains a valid drawing dimension/tap/depth/R/C/GD&T callout."""
    return len(extract_dimension_tokens(text, include_symbols=include_symbols)) > 0


def _split_bbox(bbox: BBox, start_frac: float, end_frac: float, angle: float) -> BBox:
    sf = max(0.0, min(0.98, start_frac))
    ef = max(sf + 0.02, min(1.0, end_frac))
    if sf <= 0.01 and ef >= 0.99:
        return BBox(bbox.x, bbox.y, bbox.w, bbox.h)

    if angle == 0.0:
        nx = bbox.x + bbox.w * sf
        nw = max(4.0, bbox.w * (ef - sf))
        return BBox(nx, bbox.y, nw, bbox.h)
    else:
        ny2 = bbox.y2 - bbox.h * sf
        ny1 = bbox.y2 - bbox.h * ef
        return BBox(bbox.x, ny1, bbox.w, max(4.0, ny2 - ny1))


def _bbox_iou(a: BBox, b: BBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, a.w * a.h)
    area_b = max(1.0, b.w * b.h)
    return inter / (area_a + area_b - inter)


def _bbox_containment(a: BBox, b: BBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    min_area = max(1.0, min(a.w * a.h, b.w * b.h))
    return inter / min_area


@dataclass
class _RawTextBox:
    text: str
    bbox: BBox
    confidence: float
    source: str
    angle: float


def _merge_adjacent_raw_tokens(tokens: List[_RawTextBox]) -> List[_RawTextBox]:
    """Merge closely adjacent raw tokens on the same line (e.g. 'R'+'2', 'C'+'0.5', 'DP'+'12', '깊이'+'18')."""
    if len(tokens) <= 1:
        return tokens

    horiz = [tk for tk in tokens if tk.angle == 0.0]
    vert = [tk for tk in tokens if tk.angle != 0.0]

    def _merge_group(group: List[_RawTextBox], is_vert: bool) -> List[_RawTextBox]:
        if len(group) <= 1:
            return group

        if not is_vert:
            group.sort(key=lambda t: (round(t.bbox.cy / 12.0), t.bbox.x1))
        else:
            group.sort(key=lambda t: (round(t.bbox.cx / 12.0), -t.bbox.y2))

        merged: List[_RawTextBox] = []
        used = [False] * len(group)

        for i in range(len(group)):
            if used[i]:
                continue
            cur = group[i]
            used[i] = True

            changed = True
            while changed:
                changed = False
                cur_h = cur.bbox.w if is_vert else cur.bbox.h
                best_j = -1
                best_gap = 1e9

                for j in range(len(group)):
                    if used[j]:
                        continue
                    nxt = group[j]
                    nxt_h = nxt.bbox.w if is_vert else nxt.bbox.h
                    avg_h = max(8.0, (cur_h + nxt_h) * 0.5)

                    if max(cur_h, nxt_h) > min(cur_h, nxt_h) * 2.2:
                        continue

                    if not is_vert:
                        same_line = abs(cur.bbox.cy - nxt.bbox.cy) <= avg_h * 0.65
                        gap = nxt.bbox.x1 - cur.bbox.x2
                    else:
                        same_line = abs(cur.bbox.cx - nxt.bbox.cx) <= avg_h * 0.65
                        gap = cur.bbox.y1 - nxt.bbox.y2

                    if not same_line:
                        continue

                    if -avg_h * 0.35 <= gap <= avg_h * 1.15:
                        cur_t = cur.text.strip()
                        nxt_t = nxt.text.strip()
                        should_join = (
                            bool(_MERGE_PREFIX_RE.match(cur_t))
                            or bool(_MERGE_SUFFIX_RE.match(nxt_t))
                            or (
                                gap <= avg_h * 0.9
                                and bool(re.search(r"[Mm]\d|Ø|Φ", cur_t))
                                and bool(
                                    re.match(
                                        r"^(?:DP|D\.?P|DEEP|DEPTH|깊이|↓|↧|TAP|THRU)",
                                        nxt_t,
                                        re.IGNORECASE,
                                    )
                                )
                            )
                        )
                        if should_join and gap < best_gap:
                            best_gap = gap
                            best_j = j

                if best_j >= 0:
                    nxt = group[best_j]
                    used[best_j] = True
                    cur_t = cur.text.strip()
                    nxt_t = nxt.text.strip()
                    no_space = (
                        cur_t.endswith(("-", "x", "X", "×", "Ø", "Φ", "ø", "φ", "±", "↓", "↧", "."))
                        or cur_t.upper() in ("R", "SR", "CR", "C", "CH", "M")
                        or nxt_t.startswith(("x", "X", "×", "°", "º", "-"))
                    )
                    joiner = "" if no_space else " "
                    nb = BBox(
                        min(cur.bbox.x1, nxt.bbox.x1),
                        min(cur.bbox.y1, nxt.bbox.y1),
                        max(cur.bbox.x2, nxt.bbox.x2) - min(cur.bbox.x1, nxt.bbox.x1),
                        max(cur.bbox.y2, nxt.bbox.y2) - min(cur.bbox.y1, nxt.bbox.y1),
                    )
                    cur = _RawTextBox(
                        text=f"{cur_t}{joiner}{nxt_t}",
                        bbox=nb,
                        confidence=min(1.0, (cur.confidence + nxt.confidence) * 0.5 + 0.05),
                        source=cur.source,
                        angle=cur.angle,
                    )
                    changed = True

            merged.append(cur)
        return merged

    return _merge_group(horiz, False) + _merge_group(vert, True)


class _UnifiedOCRBackend:
    """Wrapper supporting rapidocr v3 (Korean PP-OCRv5 + CUDA/DirectML/CPU) with v1 fallback."""

    def __init__(self, device_info: DeviceInfo) -> None:
        self.device_info = device_info
        self.backend_kind = "rapidocr_v3"
        self._engine = None

        if device_info.use_gpu and device_info.provider == "cuda":
            prepare_cuda_dll_paths()

        try:
            from rapidocr import EngineType, LangRec, ModelType, OCRVersion, RapidOCR

            use_cuda = device_info.use_gpu and device_info.provider == "cuda"
            use_dml = device_info.use_gpu and device_info.provider == "dml"
            # On discrete GPU, run larger 1600px tiles (fewer tiles, zero downscale loss)
            # and large recognition batches (64) to saturate GPU compute cores.
            det_limit = 1600 if device_info.use_gpu else 1280
            rec_batch = 64 if device_info.use_gpu else 16

            params = {
                "Det.engine_type": EngineType.ONNXRUNTIME,
                "Rec.engine_type": EngineType.ONNXRUNTIME,
                # We already run explicit 0-deg and 90-deg passes, so disabling Cls
                # removes an entire extra model inference pass per text box (~25% faster).
                "Global.use_cls": False,
                "Rec.lang_type": LangRec.KOREAN,
                "Rec.ocr_version": OCRVersion.PPOCRV5,
                "Rec.model_type": ModelType.MOBILE,
                "Rec.rec_batch_num": rec_batch,
                "Det.limit_side_len": det_limit,
                "Det.limit_type": "max",
                "Det.thresh": 0.16,
                "Det.box_thresh": 0.22,
                "Det.unclip_ratio": 2.0,
                "Global.text_score": 0.22,
                "EngineConfig.onnxruntime.use_cuda": use_cuda,
                "EngineConfig.onnxruntime.use_dml": use_dml,
            }
            if use_cuda:
                params["EngineConfig.onnxruntime.cuda_ep_cfg.cudnn_conv_algo_search"] = "HEURISTIC"
                params["EngineConfig.onnxruntime.cuda_ep_cfg.arena_extend_strategy"] = "kNextPowerOfTwo"
                params["EngineConfig.onnxruntime.cuda_ep_cfg.do_copy_in_default_stream"] = True

            self._engine = RapidOCR(params=params)
            self.backend_kind = "rapidocr_v3"
        except Exception:
            from rapidocr_onnxruntime import RapidOCR as LegacyRapidOCR

            self._engine = LegacyRapidOCR(
                det_limit_side_len=1280,
                det_limit_type="max",
                det_thresh=0.20,
                det_box_thresh=0.30,
                det_unclip_ratio=1.85,
                text_score=0.22,
            )
            self.backend_kind = "rapidocr_legacy"

    def run(self, image_bgr: np.ndarray) -> List[Tuple[list, str, float]]:
        if self._engine is None or image_bgr.size == 0:
            return []

        if self.backend_kind == "rapidocr_v3":
            res = self._engine(image_bgr)
            if res is None or res.boxes is None or res.txts is None or res.scores is None:
                return []
            out: List[Tuple[list, str, float]] = []
            for box, txt, sc in zip(res.boxes, res.txts, res.scores):
                out.append((box.tolist() if hasattr(box, "tolist") else box, str(txt), float(sc)))
            return out
        else:
            res, _ = self._engine(image_bgr)
            if not res:
                return []
            return [(e[0], str(e[1]), float(e[2])) for e in res if e and len(e) >= 3]


class DimensionDetector:
    """Detects dimensions, taps, tap depths, R/C values, and GD&T frames on TIF/PDF drawings."""

    _ocr_lock = threading.Lock()
    _ocr_cache: Dict[str, _UnifiedOCRBackend] = {}

    @classmethod
    def get_active_device_info(cls, device_pref: str = "auto") -> DeviceInfo:
        return resolve_compute_device(device_pref)

    @classmethod
    def _get_ocr(cls, device_pref: str = "auto") -> _UnifiedOCRBackend:
        dev = resolve_compute_device(device_pref)
        cache_key = f"{dev.provider}:{dev.use_gpu}"
        with cls._ocr_lock:
            if cache_key not in cls._ocr_cache:
                cls._ocr_cache[cache_key] = _UnifiedOCRBackend(dev)
            return cls._ocr_cache[cache_key]

    def detect(
        self,
        doc: DrawingDocument,
        page: LoadedPage,
        settings: DetectionSettings,
        progress_cb: Optional[Callable[[int, str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> List[DimensionItem]:
        """Detect dimensions, taps, tap depths, R/C values, and GD&T frames on `page`."""
        img_h, img_w = page.image_bgr.shape[:2]
        all_raw_tokens: List[_RawTextBox] = []
        candidates: List[DimensionItem] = []

        def report(pct: int, msg: str) -> None:
            if progress_cb:
                progress_cb(pct, msg)

        def cancelled() -> bool:
            return bool(cancel_check and cancel_check())

        # Step 1: PDF native vector text extraction
        if doc.source_type == "pdf" and settings.mode in ("auto", "pdf_text_only"):
            report(10, "PDF 벡터 텍스트에서 치수·탭·R·C 추출 중...")
            pdf_dims, pdf_raw = self._detect_from_pdf_text(doc, page, settings)
            candidates.extend(pdf_dims)
            all_raw_tokens.extend(pdf_raw)

        if cancelled():
            return []

        # Step 2: Korean+English PP-OCRv5 detection (discrete GPU auto-accelerated)
        ocr_backend: Optional[_UnifiedOCRBackend] = None
        if settings.mode in ("auto", "ocr_only"):
            dev = resolve_compute_device(settings.device)
            report(16, f"OCR 엔진 준비 중 ({dev.summary})...")
            ocr_backend = self._get_ocr(settings.device)
            ocr_dims, ocr_raw = self._detect_from_ocr(
                page.image_bgr,
                settings,
                ocr_backend,
                progress_cb=progress_cb,
                cancel_check=cancel_check,
            )
            candidates.extend(ocr_dims)
            all_raw_tokens.extend(ocr_raw)

        if cancelled():
            return []

        # Step 3: Dedicated GD&T Feature Control Frame detector (straightness —, perpendicularity ⊥, position ⌖, etc.)
        if settings.detect_gdt:
            report(84, "기하공차 프레임(직각도·진직도·위치도 등) 분석 중...")
            if ocr_backend is None:
                ocr_backend = self._get_ocr(settings.device)
            gdt_items = self._detect_gdt_frames(page.image_bgr, ocr_backend, settings)
            candidates.extend(gdt_items)

        if cancelled():
            return []

        # Step 4: Structural exclusion zones (outer drawing border, corner drawing-no box,
        #         revision table, circular stamps, and full Notes/주기 blocks)
        report(91, "도면 윤곽·도번·주기란·도장 영역 제외 및 중복 정리 중...")
        inner_frame = (
            self._detect_drawing_inner_frame(page.image_bgr)
            if settings.exclude_border_frame
            else None
        )
        exclude_zones: List[BBox] = []
        if settings.exclude_notes_and_stamps:
            exclude_zones.extend(self._build_exclusion_zones(page.image_bgr, all_raw_tokens, inner_frame))

        filtered = self._filter_and_deduplicate(
            candidates, exclude_zones, inner_frame, img_w, img_h, settings
        )

        # Sort in reading order (top-to-bottom bands, left-to-right) and assign 1-based IDs
        band_h = max(30.0, img_h * 0.04)
        filtered.sort(key=lambda d: (int(d.bbox.cy // band_h), d.bbox.cx))
        for idx, item in enumerate(filtered, start=1):
            item.id = idx

        report(100, f"총 {len(filtered)}개 항목 인식 완료")
        return filtered

    # ------------------------------------------------------------------ Structural Exclusion Detectors
    @staticmethod
    def _detect_drawing_inner_frame(image_bgr: np.ndarray) -> Optional[BBox]:
        """Detect the inner thick drawing border frame (excludes outer zone numbers 1..8, A..F).

        Only activates on full-sheet drawings (width >= 900, height >= 600) where long
        border lines spanning >= 75% of the sheet exist near all four edges.
        """
        h, w = image_bgr.shape[:2]
        if w < 900 or h < 600:
            return None

        min_ch = np.min(image_bgr, axis=2)
        ink = (min_ch < 190).astype(np.uint8)

        row_cov = ink.mean(axis=1)
        col_cov = ink.mean(axis=0)

        # Search within outer 7.5% bands for strong horizontal/vertical border lines (>= 72% coverage)
        band_y = max(20, int(h * 0.075))
        band_x = max(20, int(w * 0.075))

        top_lines = np.where(row_cov[:band_y] >= 0.72)[0]
        bot_lines = np.where(row_cov[h - band_y :] >= 0.72)[0] + (h - band_y)
        left_lines = np.where(col_cov[:band_x] >= 0.72)[0]
        right_lines = np.where(col_cov[w - band_x :] >= 0.72)[0] + (w - band_x)

        if top_lines.size == 0 or bot_lines.size == 0 or left_lines.size == 0 or right_lines.size == 0:
            return None

        # Pick the INNERMOST border line in each outer band (skips outer sheet line + zone strip!)
        inner_top = int(top_lines.max()) + 4
        inner_bot = int(bot_lines.min()) - 4
        inner_left = int(left_lines.max()) + 4
        inner_right = int(right_lines.min()) - 4

        if inner_right - inner_left < w * 0.78 or inner_bot - inner_top < h * 0.78:
            return None

        return BBox(
            float(inner_left),
            float(inner_top),
            float(inner_right - inner_left),
            float(inner_bot - inner_top),
        )

    def _build_exclusion_zones(
        self,
        image_bgr: np.ndarray,
        raw_tokens: List[_RawTextBox],
        inner_frame: Optional[BBox],
    ) -> List[BBox]:
        """Build exclusion zones for:
        1) Notes blocks (주기 + all consecutive body lines underneath)
        2) Circular stamps (출도, 접수, 제작용 — via both keywords and circular geometry)
        3) Revision table (수정내용 — top-right table box)
        4) Corner inverted drawing-number box (도번)
        """
        h, w = image_bgr.shape[:2]
        zones: List[BBox] = []

        # 1. Keyword-anchored circular stamps (출도, 접수, 제작용, (주)지엔티, 디앤에이)
        for tk in raw_tokens:
            if _STAMP_ANCHOR_RE.search(tk.text):
                # Circular stamps are roughly 140..280px diameter (or proportional to keyword width)
                rad = max(75.0, min(220.0, max(tk.bbox.w * 1.45, tk.bbox.h * 3.8)))
                zones.append(
                    BBox(
                        tk.bbox.cx - rad,
                        tk.bbox.cy - rad * 0.9,
                        rad * 2.0,
                        rad * 2.3,
                    )
                )

        # 2. Geometric circular stamp detector (catches stamps even if Korean text is faded/blurred)
        zones.extend(self._detect_circular_stamps(image_bgr))

        # 3. Revision table ("수정내용", "수정자", "승인자") — usually top-right corner
        for tk in raw_tokens:
            if _REV_HEADER_RE.search(tk.text):
                zones.append(
                    BBox(
                        max(0.0, tk.bbox.x1 - max(260.0, w * 0.22)),
                        max(0.0, tk.bbox.y1 - max(30.0, tk.bbox.h * 2.0)),
                        min(float(w), max(460.0, w * 0.42)),
                        max(110.0, tk.bbox.h * 6.5),
                    )
                )

        # 4. Drawing-number boxes (inverted "도번 80752538EX971" near frame corners)
        for tk in raw_tokens:
            if _DWG_NO_RE.search(tk.text):
                pad_x = max(55.0, tk.bbox.w * 0.6)
                pad_y = max(18.0, tk.bbox.h * 0.9)
                zones.append(
                    BBox(
                        tk.bbox.x1 - pad_x,
                        tk.bbox.y1 - pad_y,
                        tk.bbox.w + pad_x * 2.0,
                        tk.bbox.h + pad_y * 2.0,
                    )
                )

        # Also exclude the small top-left drawing-number strip attached to inner_frame corner
        if inner_frame is not None:
            # Many Korean military/machinery drawings place inverted "도번" box right inside top-left corner
            # Only exclude boxes that are actually bordered strips hugging the top-left corner
            zones.extend(self._detect_corner_dwgno_boxes(image_bgr, inner_frame))

        # 5. Full Notes ("주기") block expansion:
        #    When "주기" header or note body lines (MIL-, DOD-, 보호피막, 주조공차, etc.) appear,
        #    cluster all consecutive lines directly below into one contiguous exclusion box.
        note_anchors = [
            tk for tk in raw_tokens if _NOTE_HEADER_RE.match(tk.text) or _NOTE_BODY_RE.search(tk.text)
        ]
        if note_anchors:
            # Group anchors spatially into note blocks
            used_a = [False] * len(note_anchors)
            for i, anchor in enumerate(note_anchors):
                if used_a[i]:
                    continue
                used_a[i] = True
                bx1 = anchor.bbox.x1 - 24.0
                by1 = anchor.bbox.y1 - 16.0
                bx2 = anchor.bbox.x2 + 120.0
                by2 = anchor.bbox.y2 + 30.0

                # Iteratively absorb nearby note-like lines below / right of the header
                changed = True
                while changed:
                    changed = False
                    # Allow expanding downward across consecutive lines (vertical gap <= 55px)
                    for j, other in enumerate(note_anchors):
                        if used_a[j]:
                            continue
                        ob = other.bbox
                        x_near = ob.x1 <= bx2 + 180.0 and ob.x2 >= bx1 - 60.0
                        y_near = ob.y1 <= by2 + 80.0 and ob.y2 >= by1 - 40.0
                        if x_near and y_near:
                            used_a[j] = True
                            bx1 = min(bx1, ob.x1 - 20.0)
                            by1 = min(by1, ob.y1 - 12.0)
                            bx2 = max(bx2, ob.x2 + 40.0)
                            by2 = max(by2, ob.y2 + 24.0)
                            changed = True

                    # Also absorb any raw prose/spec lines sitting inside the growing note column
                    for tk in raw_tokens:
                        tb = tk.bbox
                        if (
                            tb.x1 >= bx1 - 30.0
                            and tb.x1 <= bx2 + 60.0
                            and tb.y1 >= by1 - 8.0
                            and tb.y1 <= by2 + 42.0
                        ):
                            is_prose_line = (
                                bool(_BLACKLIST_RE.search(tk.text))
                                or bool(_NUMBERED_NOTE_RE.match(tk.text))
                                or len(tk.text) >= 12
                                or ":" in tk.text
                                or "μ" in tk.text
                                or "um" in tk.text.lower()
                            )
                            if is_prose_line:
                                new_bx2 = max(bx2, tb.x2 + 28.0)
                                new_by2 = max(by2, tb.y2 + 22.0)
                                if new_bx2 > bx2 + 1.0 or new_by2 > by2 + 1.0:
                                    bx2 = new_bx2
                                    by2 = new_by2
                                    changed = True

                zones.append(BBox(bx1, by1, bx2 - bx1, by2 - by1))

        return zones

    @staticmethod
    def _detect_circular_stamps(image_bgr: np.ndarray) -> List[BBox]:
        """Detect circular approval/issue stamps (출도/접수/제작용) with horizontal date bars."""
        h, w = image_bgr.shape[:2]
        min_ch = np.min(image_bgr, axis=2)
        binary = (min_ch < 195).astype(np.uint8) * 255

        # Slight close to connect faint stamp circle arcs
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        stamp_boxes: List[BBox] = []

        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            # Stamp circles are nearly square and medium-sized (55px..360px)
            if bw < 55 or bh < 55 or bw > 380 or bh > 380:
                continue
            aspect = bw / float(bh)
            if aspect < 0.84 or aspect > 1.18:
                continue

            area = cv2.contourArea(cnt)
            perim = cv2.arcLength(cnt, True)
            if perim <= 0 or area <= 0:
                continue
            circularity = 4.0 * math.pi * area / (perim * perim)
            if circularity < 0.72:
                continue

            # Distinguish a stamp from a mechanical part hole:
            # Stamps have 2 horizontal date-band divider lines inside the middle 30%~70% height
            # (and no central crosshair centerline extending outside the circle).
            roi = binary[y : y + bh, x : x + bw]
            mid_y1 = int(bh * 0.25)
            mid_y2 = int(bh * 0.75)
            inner_x1 = int(bw * 0.12)
            inner_x2 = int(bw * 0.88)
            mid_roi = roi[mid_y1:mid_y2, inner_x1:inner_x2]
            if mid_roi.size == 0:
                continue

            row_fill = (mid_roi > 0).mean(axis=1)
            # Count distinct horizontal bar clusters spanning >= 62% of inner width
            bar_count = 0
            in_bar = False
            for val in row_fill:
                if val >= 0.62:
                    if not in_bar:
                        bar_count += 1
                        in_bar = True
                else:
                    in_bar = False

            # Also check blue-colored stamp ink (common for 출도 stamps!)
            bgr_roi = image_bgr[y : y + bh, x : x + bw]
            blue_dom = (
                (bgr_roi[:, :, 0].astype(np.int16) - bgr_roi[:, :, 2].astype(np.int16)) > 45
            ).mean()

            if bar_count >= 2 or blue_dom > 0.035:
                pad = max(6.0, bw * 0.08)
                stamp_boxes.append(BBox(x - pad, y - pad, bw + pad * 2.0, bh + pad * 2.0))

        return stamp_boxes

    @staticmethod
    def _detect_corner_dwgno_boxes(image_bgr: np.ndarray, inner_frame: BBox) -> List[BBox]:
        """Detect the narrow inverted drawing-number box hugging the top-left corner of inner_frame."""
        h, w = image_bgr.shape[:2]
        # Look only in a small region inside top-left corner of the drawing border
        rx1 = max(0, int(inner_frame.x1) - 4)
        ry1 = max(0, int(inner_frame.y1) - 4)
        rx2 = min(w, int(inner_frame.x1 + min(520, inner_frame.w * 0.28)))
        ry2 = min(h, int(inner_frame.y1 + min(110, inner_frame.h * 0.08)))
        if rx2 - rx1 < 80 or ry2 - ry1 < 20:
            return []

        roi_bgr = image_bgr[ry1:ry2, rx1:rx2]
        binary = (np.min(roi_bgr, axis=2) < 190).astype(np.uint8) * 255
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        boxes: List[BBox] = []
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw >= 80 and 16 <= bh <= 85 and x <= 25 and y <= 20:
                boxes.append(BBox(float(rx1 + x - 4), float(ry1 + y - 4), float(bw + 8), float(bh + 8)))
        return boxes

    # ------------------------------------------------------------------ GD&T Frame Detector
    def _detect_gdt_frames(
        self,
        image_bgr: np.ndarray,
        ocr: _UnifiedOCRBackend,
        settings: DetectionSettings,
    ) -> List[DimensionItem]:
        """Detect rectangular GD&T Feature Control Frames (e.g. [— | Ø0.2], [⊥ | 0.2 | B], [⌖ | Ø0.2 Ⓜ])."""
        min_ch = np.min(image_bgr, axis=2)
        binary = (min_ch < 195).astype(np.uint8) * 255

        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        frame_candidates: List[Tuple[int, int, int, int, List[int]]] = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            # Support smaller frames too (down to 12px high on lower-DPI sheets)
            if h < 12 or h > 115:
                continue
            if w < int(h * 1.65) or w > int(h * 12.0):
                continue

            roi = binary[y : y + h, x : x + w]
            border_band = 2 if h < 22 else 3
            top_cov = float(np.any(roi[:border_band, :] > 0, axis=0).mean())
            bot_cov = float(np.any(roi[-border_band:, :] > 0, axis=0).mean())
            left_cov = float(np.any(roi[:, :border_band] > 0, axis=1).mean())
            right_cov = float(np.any(roi[:, -border_band:] > 0, axis=1).mean())
            if top_cov < 0.78 or bot_cov < 0.78 or left_cov < 0.75 or right_cov < 0.75:
                continue

            # Find internal vertical divider lines spanning >= 66% of box height
            col_fill = (roi > 0).mean(axis=0)
            dividers: List[int] = []
            in_run = False
            run_start = 0
            edge_skip = max(3, border_band + 1)
            for cx in range(edge_skip, w - edge_skip):
                if col_fill[cx] >= 0.66:
                    if not in_run:
                        in_run = True
                        run_start = cx
                else:
                    if in_run:
                        dividers.append((run_start + cx - 1) // 2)
                        in_run = False
            if in_run:
                dividers.append((run_start + w - edge_skip - 1) // 2)

            if not (1 <= len(dividers) <= 5):
                continue

            # First compartment (geometric symbol cell) should be roughly square
            cell0_w = dividers[0]
            if not (0.48 * h <= cell0_w <= 1.95 * h):
                continue

            pad = max(1, min(3, h // 10))
            sym_crop = roi[pad : h - pad, pad : max(pad + 1, cell0_w - pad)]
            if sym_crop.size == 0:
                continue
            sym_density = float((sym_crop > 0).mean())
            if sym_density < 0.010 or sym_density > 0.58:
                continue

            frame_candidates.append((x, y, w, h, dividers))

        if not frame_candidates:
            return []

        frame_candidates.sort(key=lambda f: f[2] * f[3], reverse=True)
        unique_frames: List[Tuple[int, int, int, int, List[int]]] = []
        for fc in frame_candidates:
            fb = BBox(float(fc[0]), float(fc[1]), float(fc[2]), float(fc[3]))
            if any(
                _bbox_iou(fb, BBox(float(u[0]), float(u[1]), float(u[2]), float(u[3]))) > 0.6
                for u in unique_frames
            ):
                continue
            unique_frames.append(fc)

        # Prepare GD&T tolerance cell crops first, then run OCR in parallel when on GPU
        crop_jobs: List[Tuple[int, int, int, int, str, np.ndarray]] = []
        for x, y, w, h, dividers in unique_frames:
            pad = max(1, min(3, h // 10))
            cell0_w = dividers[0]
            sym_bin = binary[y + pad : y + h - pad, x + pad : x + max(pad + 1, cell0_w - pad)]
            sym_prefix = self._guess_gdt_symbol(sym_bin)

            tol_x1 = x + cell0_w + pad
            tol_x2 = x + (dividers[1] - pad if len(dividers) >= 2 else w - pad)
            tol_y1 = y + pad
            tol_y2 = y + h - pad
            if tol_x2 - tol_x1 < 8 or tol_y2 - tol_y1 < 6:
                continue

            crop = image_bgr[tol_y1:tol_y2, tol_x1:tol_x2]
            scale = max(2.2, min(4.0, 56.0 / max(1.0, float(tol_y2 - tol_y1))))
            up = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            padded = cv2.copyMakeBorder(
                up, 14, 14, 18, 18, cv2.BORDER_CONSTANT, value=(255, 255, 255)
            )
            crop_jobs.append((x, y, w, h, sym_prefix, padded))

        if not crop_jobs:
            return []

        def _eval_gdt_job(job: Tuple[int, int, int, int, str, np.ndarray]) -> Optional[DimensionItem]:
            x, y, w, h, sym_prefix, padded = job
            try:
                entries = ocr.run(padded)
            except Exception:
                entries = []

            if not entries:
                return None

            joined = " ".join(normalize_dim_text(e[1]) for e in entries if e[1]).strip()
            best_score = max(float(e[2]) for e in entries)

            # Prefer decimal tolerance values (0.001 ~ 0.999) first so "20.2" (OCR for "Ø0.2")
            # extracts "0.2" with diameter prefix instead of matching the leading "2".
            tol_m = re.search(r"([ØΦøφ¤Θ02]?)\s*(0\.\d{1,3})", joined)
            if not tol_m:
                tol_m = re.search(r"([ØΦøφ¤Θ0]?)\s*([1-5](?:\.\d{1,2})?)", joined)
            if not tol_m:
                return None

            num_val = tol_m.group(2)
            try:
                fval = float(num_val)
            except ValueError:
                return None
            if fval <= 0.0 or fval > 5.0:
                return None

            has_dia = any(ch in joined for ch in ("Ø", "Φ", "ø", "φ")) or tol_m.group(1) in ("0", "2")
            has_mmc = any(ch in joined for ch in ("Ⓜ", "@", "M", "(M)"))
            tol_label = f"{sym_prefix}{'Ø' if has_dia else ''}{num_val}{'Ⓜ' if has_mmc else ''}"

            return DimensionItem(
                id=0,
                text=tol_label,
                bbox=BBox(float(x), float(y), float(w), float(h)),
                confidence=max(0.85, best_score),
                source="gdt_frame",
                angle=0.0,
                category="기하공차",
            )

        gdt_items: List[DimensionItem] = []
        if ocr.device_info.use_gpu and len(crop_jobs) >= 2:
            workers = min(4, len(crop_jobs))
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for res in ex.map(_eval_gdt_job, crop_jobs):
                    if res is not None:
                        gdt_items.append(res)
        else:
            for job in crop_jobs:
                res = _eval_gdt_job(job)
                if res is not None:
                    gdt_items.append(res)

        return gdt_items

    @staticmethod
    def _guess_gdt_symbol(sym_bin: np.ndarray) -> str:
        """Identify simple geometric symbols like straightness '—' or perpendicularity '⊥'."""
        if sym_bin.size == 0:
            return ""
        ys, xs = np.where(sym_bin > 0)
        if xs.size == 0:
            return ""
        sw = int(xs.max() - xs.min() + 1)
        sh = int(ys.max() - ys.min() + 1)
        if sh > 0 and sw >= max(7, int(sh * 3.0)):
            return "— "
        # Perpendicularity '⊥': wide flat base at the bottom + vertical stem in center
        if sh >= 6 and sw >= 6:
            bot_row = sym_bin[max(0, int(ys.max()) - 2) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
            top_row = sym_bin[int(ys.min()) : min(sym_bin.shape[0], int(ys.min()) + 3), int(xs.min()) : int(xs.max()) + 1]
            if bot_row.size > 0 and top_row.size > 0:
                if (bot_row > 0).mean() > 0.55 and (top_row > 0).mean() < 0.35:
                    return "⊥ "
        return ""

    # ------------------------------------------------------------------ Token conversion
    def _raw_tokens_to_dimensions(
        self,
        raw_tokens: List[_RawTextBox],
        settings: DetectionSettings,
    ) -> Tuple[List[DimensionItem], List[_RawTextBox]]:
        merged = _merge_adjacent_raw_tokens(raw_tokens)
        results: List[DimensionItem] = []

        for raw in merged:
            extracted = extract_dimension_tokens(
                raw.text,
                include_symbols=settings.include_symbols,
                split_tap_depth=settings.split_tap_depth,
            )
            if not extracted:
                continue

            for tok_text, category, sf, ef in extracted:
                min_conf = settings.min_confidence
                if category in ("탭", "탭깊이", "R값", "C값", "기하공차"):
                    min_conf = min(min_conf, 0.28)
                # Suppress low-confidence or stray single-digit numbers (e.g. "2" split off from "2개소")
                if category == "치수" and len(tok_text) == 1 and tok_text.isdigit():
                    # Check if a Korean count fragment ("개소" / "소") sits right next to it
                    near_count = any(
                        abs(other.bbox.cy - raw.bbox.cy) <= max(12.0, raw.bbox.h)
                        and -5.0 <= (other.bbox.x1 - raw.bbox.x2) <= raw.bbox.h * 1.5
                        and any(ch in other.text for ch in ("개", "소"))
                        for other in merged
                        if other is not raw
                    )
                    if near_count:
                        continue
                    min_conf = max(min_conf, 0.85)

                if raw.confidence < min_conf:
                    continue

                sub_bbox = _split_bbox(raw.bbox, sf, ef, raw.angle)
                results.append(
                    DimensionItem(
                        id=0,
                        text=tok_text,
                        bbox=sub_bbox,
                        confidence=raw.confidence,
                        source=raw.source,
                        angle=raw.angle,
                        category=category,
                    )
                )
        return results, merged

    # ------------------------------------------------------------------ PDF Text Extraction
    def _detect_from_pdf_text(
        self,
        doc: DrawingDocument,
        page: LoadedPage,
        settings: DetectionSettings,
    ) -> Tuple[List[DimensionItem], List[_RawTextBox]]:
        pdf_doc = doc.get_pdf_document()
        if pdf_doc is None:
            return [], []

        pdf_page = pdf_doc[page.page_index]
        rect = pdf_page.rect
        if rect.width <= 0 or rect.height <= 0:
            return [], []

        img_h, img_w = page.image_bgr.shape[:2]
        scale_x = img_w / rect.width
        scale_y = img_h / rect.height

        raw_dict = pdf_page.get_text("dict")
        raw_tokens: List[_RawTextBox] = []

        for block in raw_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                direction = line.get("dir", (1.0, 0.0))
                dx, dy = float(direction[0]), float(direction[1])
                angle = 90.0 if abs(dy) > abs(dx) else 0.0

                spans = line.get("spans", [])
                if not spans:
                    continue

                grouped = self._group_pdf_spans(spans, angle)
                for token_text, (x0, y0, x1, y1) in grouped:
                    bx = (x0 - rect.x0) * scale_x
                    by = (y0 - rect.y0) * scale_y
                    bw = max(1.0, (x1 - x0) * scale_x)
                    bh = max(1.0, (y1 - y0) * scale_y)
                    raw_tokens.append(
                        _RawTextBox(
                            text=token_text,
                            bbox=BBox(bx, by, bw, bh),
                            confidence=1.0,
                            source="pdf_text",
                            angle=angle,
                        )
                    )

        word_tokens: List[_RawTextBox] = []
        for w in pdf_page.get_text("words"):
            x0, y0, x1, y1, word_text = w[0], w[1], w[2], w[3], str(w[4])
            bx = (x0 - rect.x0) * scale_x
            by = (y0 - rect.y0) * scale_y
            bw = max(1.0, (x1 - x0) * scale_x)
            bh = max(1.0, (y1 - y0) * scale_y)
            angle = 90.0 if bh > bw * 1.4 else 0.0
            word_tokens.append(
                _RawTextBox(
                    text=word_text,
                    bbox=BBox(bx, by, bw, bh),
                    confidence=0.98,
                    source="pdf_text",
                    angle=angle,
                )
            )

        res_lines, m1 = self._raw_tokens_to_dimensions(raw_tokens, settings)
        res_words, m2 = self._raw_tokens_to_dimensions(word_tokens, settings)
        return res_lines + res_words, m1 + m2

    @staticmethod
    def _group_pdf_spans(
        spans: list, angle: float
    ) -> List[Tuple[str, Tuple[float, float, float, float]]]:
        groups: List[Tuple[str, Tuple[float, float, float, float]]] = []
        for sp in spans:
            txt = str(sp.get("text", "")).strip()
            if not txt:
                continue
            bbox = sp.get("bbox")
            if not bbox or len(bbox) < 4:
                continue
            x0, y0, x1, y1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
            fsize = float(sp.get("size", 10.0))
            if not groups:
                groups.append((txt, (x0, y0, x1, y1)))
                continue

            prev_txt, (px0, py0, px1, py1) = groups[-1]
            if angle == 0.0:
                gap = x0 - px1
                same_band = abs((y0 + y1) / 2 - (py0 + py1) / 2) <= max(4.0, fsize * 0.65)
                close = -fsize * 0.35 <= gap <= fsize * 0.95
            else:
                gap = py0 - y1
                alt_gap = y0 - py1
                same_band = abs((x0 + x1) / 2 - (px0 + px1) / 2) <= max(4.0, fsize * 0.65)
                close = (-fsize * 0.35 <= gap <= fsize * 0.95) or (
                    -fsize * 0.35 <= alt_gap <= fsize * 0.95
                )

            if same_band and close:
                sep = "" if gap <= fsize * 0.22 else " "
                groups[-1] = (
                    prev_txt + sep + txt,
                    (min(px0, x0), min(py0, y0), max(px1, x1), max(py1, y1)),
                )
            else:
                groups.append((txt, (x0, y0, x1, y1)))
        return groups

    # ------------------------------------------------------------------ Image OCR
    def _detect_from_ocr(
        self,
        image_bgr: np.ndarray,
        settings: DetectionSettings,
        ocr: _UnifiedOCRBackend,
        progress_cb: Optional[Callable[[int, str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Tuple[List[DimensionItem], List[_RawTextBox]]:
        img_h, img_w = image_bgr.shape[:2]

        passes: List[Tuple[float, np.ndarray]] = [(0.0, image_bgr)]
        if settings.detect_vertical:
            rot_cw = cv2.rotate(image_bgr, cv2.ROTATE_90_CLOCKWISE)
            passes.append((90.0, rot_cw))

        all_items: List[DimensionItem] = []
        all_raw: List[_RawTextBox] = []

        # On GPU, use 1600px tiles (matches Det.limit_side_len=1600 -> ~40% fewer tiles, zero downscale loss)
        eff_tile_size = max(int(settings.tile_size), 1600) if ocr.device_info.use_gpu else int(settings.tile_size)

        tile_jobs: List[Tuple[float, np.ndarray, int, int, int, int]] = []
        for angle, work_img in passes:
            wh, ww = work_img.shape[:2]
            tiles = self._compute_tiles(ww, wh, settings, override_tile_size=eff_tile_size)
            for tx, ty, tw, th in tiles:
                tile = work_img[ty : ty + th, tx : tx + tw]
                # Fast blank-tile skip before queuing to GPU
                if tile.size == 0 or int(tile.min()) > 242:
                    continue
                tile_jobs.append((angle, work_img, tx, ty, tw, th))

        if not tile_jobs:
            return [], []

        total_jobs = len(tile_jobs)
        margin_touch = 4

        def _process_one_tile(
            job: Tuple[float, np.ndarray, int, int, int, int]
        ) -> Tuple[float, List[DimensionItem], List[_RawTextBox]]:
            angle, work_img, tx, ty, tw, th = job
            if cancel_check and cancel_check():
                return (angle, [], [])

            tile = work_img[ty : ty + th, tx : tx + tw]
            try:
                ocr_result = ocr.run(tile)
            except Exception:
                ocr_result = []

            if not ocr_result:
                return (angle, [], [])

            wh, ww = work_img.shape[:2]
            tile_raw_tokens: List[_RawTextBox] = []

            for poly, raw_text, score in ocr_result:
                norm = normalize_dim_text(raw_text)
                if not norm:
                    continue

                xs = [float(pt[0]) for pt in poly]
                ys = [float(pt[1]) for pt in poly]
                lx1, ly1, lx2, ly2 = min(xs), min(ys), max(xs), max(ys)

                clipped = (
                    (tx > 0 and lx1 <= margin_touch)
                    or (ty > 0 and ly1 <= margin_touch)
                    or (tx + tw < ww and lx2 >= tw - margin_touch)
                    or (ty + th < wh and ly2 >= th - margin_touch)
                )
                eff_score = score * (0.75 if clipped else 1.0)

                gx1 = tx + lx1
                gy1 = ty + ly1
                gx2 = tx + lx2
                gy2 = ty + ly2

                if angle == 0.0:
                    ox1, oy1, ox2, oy2 = gx1, gy1, gx2, gy2
                else:
                    ox1 = gy1
                    ox2 = gy2
                    oy1 = (img_h - 1.0) - gx2
                    oy2 = (img_h - 1.0) - gx1

                ox1 = max(0.0, min(float(img_w - 1), ox1))
                oy1 = max(0.0, min(float(img_h - 1), oy1))
                ox2 = max(ox1 + 1.0, min(float(img_w), ox2))
                oy2 = max(oy1 + 1.0, min(float(img_h), oy2))

                bw = ox2 - ox1
                bh = oy2 - oy1

                if angle == 90.0 and bw > bh * 1.25 and len(norm) >= 2:
                    continue

                tile_raw_tokens.append(
                    _RawTextBox(
                        text=norm,
                        bbox=BBox(ox1, oy1, bw, bh),
                        confidence=eff_score,
                        source="ocr",
                        angle=angle,
                    )
                )

            dims_from_tile, merged_raw = self._raw_tokens_to_dimensions(tile_raw_tokens, settings)
            return (angle, dims_from_tile, merged_raw)

        # On discrete GPU, run 4 parallel tile workers so CPU pre/post-processing overlaps
        # with CUDA kernel execution, maximizing GPU utilization and cutting total runtime.
        if ocr.device_info.use_gpu and total_jobs >= 2:
            workers = min(4, total_jobs)
            completed = 0
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futures = [ex.submit(_process_one_tile, job) for job in tile_jobs]
                for fut in as_completed(futures):
                    if cancel_check and cancel_check():
                        for f in futures:
                            f.cancel()
                        return [], []
                    angle, dims_t, raw_t = fut.result()
                    all_items.extend(dims_t)
                    all_raw.extend(raw_t)
                    completed += 1
                    if progress_cb:
                        pct = 18 + int(64 * (completed / total_jobs))
                        progress_cb(
                            pct,
                            f"GPU 병렬 OCR 처리 중 ({completed}/{total_jobs} 타일)...",
                        )
        else:
            for job_idx, job in enumerate(tile_jobs):
                if cancel_check and cancel_check():
                    return [], []
                if progress_cb:
                    pct = 18 + int(64 * (job_idx / total_jobs))
                    dir_label = "가로" if job[0] == 0.0 else "세로"
                    progress_cb(
                        pct,
                        f"OCR 치수·탭·R·C 탐색 중 ({dir_label} {job_idx + 1}/{total_jobs})...",
                    )
                _, dims_t, raw_t = _process_one_tile(job)
                all_items.extend(dims_t)
                all_raw.extend(raw_t)

        return all_items, all_raw

    @staticmethod
    def _compute_tiles(
        width: int,
        height: int,
        settings: DetectionSettings,
        override_tile_size: Optional[int] = None,
    ) -> List[Tuple[int, int, int, int]]:
        ts_cfg = override_tile_size if override_tile_size is not None else int(settings.tile_size)
        if not settings.use_tiling or (width <= ts_cfg and height <= ts_cfg):
            return [(0, 0, width, height)]

        ts = max(600, ts_cfg)
        ov = min(ts // 3, max(120, int(settings.tile_overlap)))
        step = ts - ov

        xs = list(range(0, max(1, width - ts + 1), step))
        if xs[-1] + ts < width:
            xs.append(max(0, width - ts))

        ys = list(range(0, max(1, height - ts + 1), step))
        if ys[-1] + ts < height:
            ys.append(max(0, height - ts))

        tiles: List[Tuple[int, int, int, int]] = []
        for y in ys:
            th = min(ts, height - y)
            for x in xs:
                tw = min(ts, width - x)
                tiles.append((x, y, tw, th))
        return tiles

    def _filter_and_deduplicate(
        self,
        items: List[DimensionItem],
        exclude_zones: List[BBox],
        inner_frame: Optional[BBox],
        img_w: int,
        img_h: int,
        settings: DetectionSettings,
    ) -> List[DimensionItem]:
        tb_x = img_w * (1.0 - settings.title_block_width_ratio)
        tb_y = img_h * (1.0 - settings.title_block_height_ratio)
        margin_x = img_w * settings.exclude_border_margin_ratio
        margin_y = img_h * settings.exclude_border_margin_ratio

        valid: List[DimensionItem] = []
        for item in items:
            b = item.bbox
            char_h = b.h if item.angle == 0.0 else b.w
            if char_h < settings.min_text_height_px or char_h > settings.max_text_height_px:
                continue

            # 1. Outer drawing border exclusion (exact detected inner frame if present, else ratio margin)
            if inner_frame is not None:
                if (
                    b.cx < inner_frame.x1
                    or b.cx > inner_frame.x2
                    or b.cy < inner_frame.y1
                    or b.cy > inner_frame.y2
                ):
                    continue
            elif settings.exclude_border_margin_ratio > 0:
                if (
                    b.cx < margin_x
                    or b.cx > img_w - margin_x
                    or b.cy < margin_y
                    or b.cy > img_h - margin_y
                ):
                    continue

            # 2. Bottom-right title block exclusion
            if settings.exclude_title_block:
                if b.cx >= tb_x and b.cy >= tb_y:
                    continue

            # 3. Structural exclusion zones: Notes (주기), Stamps (도장), Revision table (수정내용), Drawing-No box (도번)
            if exclude_zones:
                inside_excluded = any(
                    ez.x1 <= b.cx <= ez.x2 and ez.y1 <= b.cy <= ez.y2 for ez in exclude_zones
                )
                if inside_excluded:
                    continue

            valid.append(item)

        def priority(d: DimensionItem) -> Tuple[int, int, int, float, int]:
            gdt_frame_bonus = 2 if d.source == "gdt_frame" else 0
            cat_score = 1 if d.category in ("기하공차", "탭", "탭깊이", "R값", "C값") else 0
            src_score = 2 if d.source == "pdf_text" else 1
            orient_bonus = 0.05 if (
                (d.angle == 0.0 and d.bbox.w >= d.bbox.h * 0.75)
                or (d.angle == 90.0 and d.bbox.h >= d.bbox.w * 0.75)
            ) else 0.0
            return (gdt_frame_bonus, cat_score, src_score, d.confidence + orient_bonus, len(d.text))

        valid.sort(key=priority, reverse=True)

        kept: List[DimensionItem] = []
        for cand in valid:
            duplicate = False
            for existing in kept:
                iou = _bbox_iou(cand.bbox, existing.bbox)
                cont = _bbox_containment(cand.bbox, existing.bbox)
                if iou > 0.30 or cont > 0.65:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(cand)

        return kept
