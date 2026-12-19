from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple


@dataclass
class BBox:
    """Axis-aligned bounding box in rendered page pixel coordinates."""

    x: float
    y: float
    w: float
    h: float

    @property
    def x1(self) -> float:
        return self.x

    @property
    def y1(self) -> float:
        return self.y

    @property
    def x2(self) -> float:
        return self.x + self.w

    @property
    def y2(self) -> float:
        return self.y + self.h

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.h / 2.0

    def as_int_tuple(self) -> Tuple[int, int, int, int]:
        return (int(round(self.x)), int(round(self.y)), int(round(self.w)), int(round(self.h)))

    def intersects(self, other: "BBox", padding: float = 0.0) -> bool:
        return not (
            self.x2 + padding <= other.x1
            or other.x2 + padding <= self.x1
            or self.y2 + padding <= other.y1
            or other.y2 + padding <= self.y1
        )


@dataclass
class DimensionItem:
    """A detected dimension, tap, tap depth, R, or C callout on a drawing page."""

    id: int
    text: str
    bbox: BBox
    confidence: float = 1.0
    source: str = "ocr"  # "ocr" or "pdf_text"
    angle: float = 0.0  # 0 or 90 degrees
    enabled: bool = True
    category: str = "치수"  # "치수", "탭", "탭깊이", "R값", "C값", "기하공차"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "text": self.text,
            "bbox": asdict(self.bbox),
            "confidence": self.confidence,
            "source": self.source,
            "angle": self.angle,
            "enabled": self.enabled,
            "category": self.category,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DimensionItem":
        return cls(
            id=int(data["id"]),
            text=str(data["text"]),
            bbox=BBox(**data["bbox"]),
            confidence=float(data.get("confidence", 1.0)),
            source=str(data.get("source", "ocr")),
            angle=float(data.get("angle", 0.0)),
            enabled=bool(data.get("enabled", True)),
            category=str(data.get("category", "치수")),
        )


@dataclass
class TextBoxItem:
    """A text box placed near a detected dimension (or manually added)."""

    id: int
    dimension_id: Optional[int]  # None if manually added
    bbox: BBox
    text: str = ""
    anchor_point: Optional[Tuple[float, float]] = None  # Anchor on/near dimension
    overlapping: bool = False  # True if no 100% clean empty space existed within radius
    overlap_ratio: float = 0.0
    manual: bool = False
    visible: bool = True

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "dimension_id": self.dimension_id,
            "bbox": asdict(self.bbox),
            "text": self.text,
            "anchor_point": list(self.anchor_point) if self.anchor_point else None,
            "overlapping": self.overlapping,
            "overlap_ratio": self.overlap_ratio,
            "manual": self.manual,
            "visible": self.visible,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TextBoxItem":
        ap = data.get("anchor_point")
        return cls(
            id=int(data["id"]),
            dimension_id=data.get("dimension_id"),
            bbox=BBox(**data["bbox"]),
            text=str(data.get("text", "")),
            anchor_point=(float(ap[0]), float(ap[1])) if ap else None,
            overlapping=bool(data.get("overlapping", False)),
            overlap_ratio=float(data.get("overlap_ratio", 0.0)),
            manual=bool(data.get("manual", False)),
            visible=bool(data.get("visible", True)),
        )


@dataclass
class DetectionSettings:
    """Settings controlling dimension detection."""

    mode: str = "auto"  # "auto" (PDF text + OCR hybrid), "ocr_only", "pdf_text_only"
    detect_vertical: bool = True  # Also scan 90-degree rotated drawing for vertical dimensions
    use_tiling: bool = True  # Tile large high-res drawings so small digits/R/C/M are not lost
    tile_size: int = 1280
    tile_overlap: int = 240
    min_confidence: float = 0.35
    device: str = "auto"  # "auto" (discrete GPU if present, else CPU), "gpu", "cpu"
    detect_gdt: bool = True  # Detect GD&T Feature Control Frames (straightness, position, etc.)
    include_symbols: bool = True  # Include Tap(M/PT), Depth(DP), R, C, Ø, ±, ° etc.
    split_tap_depth: bool = True  # Split combined callouts like "4-M6 DP12" into Tap + Tap Depth boxes
    exclude_title_block: bool = True  # Ignore bottom-right title block area
    exclude_border_frame: bool = True  # Auto-detect drawing outer border & corner drawing-no box
    exclude_notes_and_stamps: bool = True  # Auto-exclude Notes (주기), Revision table (수정내용), and Stamps (도장)
    title_block_width_ratio: float = 0.28
    title_block_height_ratio: float = 0.16
    exclude_border_margin_ratio: float = 0.025  # Fallback margin if outer border line is not found
    min_text_height_px: int = 6
    max_text_height_px: int = 180
    pdf_render_dpi: int = 240


@dataclass
class PlacementSettings:
    """Settings controlling empty-space search and text box appearance."""

    auto_box_size: bool = True  # Scale box height/width based on dimension text size
    box_width_px: int = 130
    box_height_px: int = 52
    min_box_width_px: int = 85
    min_box_height_px: int = 36
    max_box_width_px: int = 260
    max_box_height_px: int = 120
    ink_threshold: int = 228  # Pixels darker than this count as drawing geometry/ink
    ink_clearance_px: int = 5  # Safety padding around all drawing lines/ink
    box_padding_px: int = 6  # Minimum gap between adjacent text boxes
    min_gap_from_dim_px: int = 8  # Minimum distance from the dimension itself
    max_search_radius_px: int = 320  # Maximum distance from dimension to look for empty space
    search_step_px: int = 6  # Grid step for candidate evaluation
    preferred_direction: str = "any"  # "any", "top", "right", "bottom", "left"
    label_template: str = "empty"  # "empty", "index", "dimension", "index_dim", "custom"
    custom_prefix: str = ""
    show_leader_line: bool = True
    border_color: Tuple[int, int, int] = (220, 38, 38)  # RGB red
    fill_color: Tuple[int, int, int] = (255, 255, 255)  # RGB white
    fill_opacity: float = 0.92
    text_color: Tuple[int, int, int] = (0, 82, 204)  # RGB vivid blue for text box contents
    border_width_px: float = 1.5
    match_drawing_font_size: bool = True  # Auto-match all box text sizes to median drawing dimension height
    effective_char_px: float = 0.0  # Runtime median dimension character height (px) for current page
    font_size_pt: float = 22.0


@dataclass
class PageData:
    """Holds per-page metadata and detection/placement results."""

    page_index: int
    width_px: int
    height_px: int
    dpi_x: float
    dpi_y: float
    pdf_width_pt: float = 0.0
    pdf_height_pt: float = 0.0
    dimensions: List[DimensionItem] = field(default_factory=list)
    text_boxes: List[TextBoxItem] = field(default_factory=list)
