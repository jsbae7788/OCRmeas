from __future__ import annotations

import math
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

from .models import BBox, DimensionItem, PlacementSettings, TextBoxItem


class EmptySpaceAnalyzer:
    """Finds clean empty spaces near dimensions without covering drawing geometry."""

    def __init__(
        self,
        image_bgr: np.ndarray,
        dimensions: List[DimensionItem],
        settings: PlacementSettings,
    ) -> None:
        self.height, self.width = image_bgr.shape[:2]
        self.settings = settings
        self.dimensions = dimensions

        # 1. Detect all drawing ink (use min across BGR channels so colored CAD lines
        #    such as red/blue/green dimensions and centerlines are never missed).
        min_channel = np.min(image_bgr, axis=2)
        raw_ink = (min_channel < int(settings.ink_threshold)).astype(np.uint8)

        # Protect all detected dimension bounding boxes as occupied geometry too
        raw_occupied = raw_ink.copy()
        for dim in dimensions:
            x1 = max(0, int(math.floor(dim.bbox.x1)) - 2)
            y1 = max(0, int(math.floor(dim.bbox.y1)) - 2)
            x2 = min(self.width, int(math.ceil(dim.bbox.x2)) + 2)
            y2 = min(self.height, int(math.ceil(dim.bbox.y2)) + 2)
            if x2 > x1 and y2 > y1:
                raw_occupied[y1:y2, x1:x2] = 1

        self.raw_mask = raw_occupied

        # 2. Dilate occupied mask by safety clearance so boxes never touch lines
        clearance = max(0, int(settings.ink_clearance_px))
        if clearance > 0:
            ksize = 2 * clearance + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
            strict_mask = cv2.dilate(raw_occupied, kernel)
        else:
            strict_mask = raw_occupied.copy()

        self.strict_mask = strict_mask

        # 3. Integral images for O(1) rectangle ink-pixel summation
        self.integral_raw = cv2.integral(self.raw_mask, sdepth=cv2.CV_32S)
        self.integral_strict = cv2.integral(self.strict_mask, sdepth=cv2.CV_32S)

        # 4. Distance transform from raw geometry (computed on 0.5x downsampled mask for 4x speed on huge sheets)
        free_space = (1 - self.raw_mask).astype(np.uint8)
        if max(self.width, self.height) > 2200:
            small_free = cv2.resize(
                free_space,
                (max(1, self.width // 2), max(1, self.height // 2)),
                interpolation=cv2.INTER_NEAREST,
            )
            small_dist = cv2.distanceTransform(small_free, cv2.DIST_L2, 3) * 2.0
            self.dist_map = cv2.resize(
                small_dist, (self.width, self.height), interpolation=cv2.INTER_LINEAR
            )
        else:
            self.dist_map = cv2.distanceTransform(free_space, cv2.DIST_L2, 3)

        # Page boundary margin so boxes stay comfortably inside the sheet
        self.page_margin = max(6, min(20, int(min(self.width, self.height) * 0.008)))

        # Representative drawing dimension ink height (median across detected dimensions)
        self.rep_char_px: float = self.estimate_representative_char_px(image_bgr, dimensions)

    @staticmethod
    def estimate_representative_char_px(
        image_bgr: np.ndarray,
        dimensions: List[DimensionItem],
    ) -> float:
        """Compute the median actual character height (px) of detected drawing dimensions."""
        if not dimensions:
            return 0.0

        h_img, w_img = image_bgr.shape[:2]
        min_ch = np.min(image_bgr, axis=2)

        # Prefer regular dimensions/R/C/Tap over bordered GD&T frames (frames include outer border padding)
        primary = [d for d in dimensions if d.category != "기하공차" and d.source != "manual"]
        pool = primary if primary else dimensions

        heights: List[float] = []
        for d in pool:
            b = d.bbox
            box_char_h = b.h if d.angle == 0.0 else b.w
            if box_char_h <= 4.0:
                continue

            # Measure actual ink span inside bbox along character height axis
            x1 = max(0, int(math.floor(b.x1)))
            y1 = max(0, int(math.floor(b.y1)))
            x2 = min(w_img, int(math.ceil(b.x2)))
            y2 = min(h_img, int(math.ceil(b.y2)))
            measured = 0.0
            if x2 > x1 and y2 > y1:
                roi_ink = min_ch[y1:y2, x1:x2] < 210
                if d.angle == 0.0:
                    row_has = np.any(roi_ink, axis=1)
                    ys = np.where(row_has)[0]
                    if ys.size >= 3:
                        ink_span = float(ys[-1] - ys[0] + 1)
                        # Guard against leader underline touching the bottom of the box
                        if ink_span <= box_char_h * 0.94:
                            measured = ink_span
                else:
                    col_has = np.any(roi_ink, axis=0)
                    xs = np.where(col_has)[0]
                    if xs.size >= 3:
                        ink_span = float(xs[-1] - xs[0] + 1)
                        if ink_span <= box_char_h * 0.94:
                            measured = ink_span

            if measured <= 4.0:
                measured = box_char_h * 0.82
            heights.append(measured)

        if not heights:
            return 0.0
        return float(np.median(heights))

    def get_unified_box_size(self) -> Tuple[int, int]:
        """Return a uniform (width, height) scaled cleanly to the drawing's representative dimension size."""
        s = self.settings
        if not s.auto_box_size or self.rep_char_px <= 0.0:
            return (max(24, int(s.box_width_px)), max(16, int(s.box_height_px)))

        bh = int(round(self.rep_char_px * 1.72))
        bh = max(s.min_box_height_px, min(s.max_box_height_px, bh))

        # Wide enough for short Korean instrument names ("R게이지", "탭게이지", "2차원", "V.C")
        bw = int(round(self.rep_char_px * 4.6))
        bw = max(s.min_box_width_px, min(s.max_box_width_px, bw))
        return (bw, bh)

    def get_overlay_mask_rgba(self) -> np.ndarray:
        """Return an RGBA visualization of occupied areas for UI preview."""
        rgba = np.zeros((self.height, self.width, 4), dtype=np.uint8)
        # Strict clearance zone in light amber
        rgba[self.strict_mask > 0] = (245, 158, 11, 55)
        # Raw drawing ink in semi-transparent crimson
        rgba[self.raw_mask > 0] = (220, 38, 38, 110)
        return rgba

    def compute_overlap_ratio(self, bbox: BBox) -> Tuple[int, float]:
        """Return (overlapping_raw_pixels, ratio) for any bounding box."""
        x1 = max(0, min(self.width - 1, int(round(bbox.x1))))
        y1 = max(0, min(self.height - 1, int(round(bbox.y1))))
        x2 = max(x1 + 1, min(self.width, int(round(bbox.x2))))
        y2 = max(y1 + 1, min(self.height, int(round(bbox.y2))))
        area = max(1, (x2 - x1) * (y2 - y1))
        pix = int(
            self.integral_raw[y2, x2]
            - self.integral_raw[y1, x2]
            - self.integral_raw[y2, x1]
            + self.integral_raw[y1, x1]
        )
        return pix, pix / float(area)

    def _local_density(self, dim: DimensionItem, radius: int = 120) -> float:
        x1 = max(0, int(dim.bbox.cx) - radius)
        y1 = max(0, int(dim.bbox.cy) - radius)
        x2 = min(self.width, int(dim.bbox.cx) + radius)
        y2 = min(self.height, int(dim.bbox.cy) + radius)
        area = max(1, (x2 - x1) * (y2 - y1))
        occupied = int(
            self.integral_strict[y2, x2]
            - self.integral_strict[y1, x2]
            - self.integral_strict[y2, x1]
            + self.integral_strict[y1, x1]
        )
        return occupied / float(area)

    def _compute_box_size(self, dim: DimensionItem) -> Tuple[int, int]:
        s = self.settings
        if not s.auto_box_size:
            return (max(24, int(s.box_width_px)), max(16, int(s.box_height_px)))

        # Use uniform box size matching the drawing's representative dimension height
        if s.match_drawing_font_size and self.rep_char_px > 0.0:
            return self.get_unified_box_size()

        char_h = dim.bbox.h if dim.angle == 0.0 else dim.bbox.w
        char_w = dim.bbox.w if dim.angle == 0.0 else dim.bbox.h

        bh = int(round(char_h * 1.45))
        bh = max(s.min_box_height_px, min(s.max_box_height_px, bh))

        bw = int(round(max(bh * 2.5, char_w * 1.25)))
        bw = max(s.min_box_width_px, min(s.max_box_width_px, bw))
        return (bw, bh)

    def _format_initial_text(self, dim: DimensionItem) -> str:
        tpl = self.settings.label_template
        prefix = self.settings.custom_prefix
        if tpl == "empty":
            return ""
        if tpl == "index":
            return f"{prefix}{dim.id}"
        if tpl == "dimension":
            return f"{prefix}{dim.text}"
        if tpl == "index_dim":
            return f"#{dim.id} {dim.text}"
        if tpl == "custom":
            return f"{prefix}"
        return ""

    @staticmethod
    def compute_anchor_point(dim_bbox: BBox, box_bbox: BBox) -> Tuple[float, float]:
        """Point on the perimeter of `dim_bbox` closest to the center of `box_bbox`."""
        ax = max(dim_bbox.x1, min(dim_bbox.x2, box_bbox.cx))
        ay = max(dim_bbox.y1, min(dim_bbox.y2, box_bbox.cy))
        return (float(ax), float(ay))

    @staticmethod
    def compute_leader_endpoints(
        dim_bbox: BBox, box_bbox: BBox
    ) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Compute clean leader endpoints from outside `dim_bbox` to edge of `box_bbox`."""
        # Start on perimeter of dim_bbox closest to box center
        sx = max(dim_bbox.x1, min(dim_bbox.x2, box_bbox.cx))
        sy = max(dim_bbox.y1, min(dim_bbox.y2, box_bbox.cy))

        # End on perimeter of box_bbox closest to start point
        ex = max(box_bbox.x1, min(box_bbox.x2, sx))
        ey = max(box_bbox.y1, min(box_bbox.y2, sy))

        # Slight offset from dim_bbox so leader doesn't touch digits
        dx = ex - sx
        dy = ey - sy
        dist = math.hypot(dx, dy)
        if dist > 6.0:
            sx += (dx / dist) * 3.0
            sy += (dy / dist) * 3.0

        return ((float(sx), float(sy)), (float(ex), float(ey)))

    def place_all(
        self,
        existing_boxes: Optional[List[TextBoxItem]] = None,
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> List[TextBoxItem]:
        """Find optimal non-overlapping empty spaces for all enabled dimensions."""
        enabled_dims = [d for d in self.dimensions if d.enabled]
        if not enabled_dims:
            return []

        # Sort by local density descending so crowded dimensions claim nearby spaces first
        ordered = sorted(
            enabled_dims,
            key=lambda d: self._local_density(d),
            reverse=True,
        )

        placed_boxes: List[BBox] = []
        if existing_boxes:
            for tb in existing_boxes:
                if tb.visible:
                    placed_boxes.append(tb.bbox)

        results_by_dim_id: dict[int, TextBoxItem] = {}
        total = len(ordered)

        for idx, dim in enumerate(ordered):
            if progress_cb:
                pct = int(100 * idx / max(1, total))
                progress_cb(pct, f"빈 공간 탐색 중 ({idx + 1}/{total}): {dim.text}")

            tb = self._find_best_for_dim(dim, placed_boxes)
            placed_boxes.append(tb.bbox)
            results_by_dim_id[dim.id] = tb

        # Return in original dimension ID order
        ordered_results = [
            results_by_dim_id[d.id] for d in enabled_dims if d.id in results_by_dim_id
        ]
        if progress_cb:
            progress_cb(100, f"글상자 {len(ordered_results)}개 배치 완료")
        return ordered_results

    def find_single_clean_spot(
        self,
        dim: DimensionItem,
        other_boxes: List[BBox],
    ) -> TextBoxItem:
        return self._find_best_for_dim(dim, other_boxes)

    def _find_best_for_dim(
        self,
        dim: DimensionItem,
        placed_boxes: List[BBox],
    ) -> TextBoxItem:
        bw, bh = self._compute_box_size(dim)
        s = self.settings

        # Try primary search radius first; if no 0-ink spot found, expand radius once
        radii = [int(s.max_search_radius_px), int(s.max_search_radius_px * 1.65)]
        best_choice: Optional[Tuple[int, int, bool, float]] = None

        for attempt, radius in enumerate(radii):
            choice = self._search_grid(dim, bw, bh, radius, placed_boxes)
            if choice is not None:
                x, y, raw_pix, overlap_ratio = choice
                if raw_pix == 0:
                    best_choice = (x, y, False, 0.0)
                    break
                if best_choice is None or overlap_ratio < best_choice[3]:
                    best_choice = (x, y, True, overlap_ratio)

        if best_choice is None:
            # Ultimate fallback: place right above or below dimension clamped inside page
            fx = max(self.page_margin, min(self.width - self.page_margin - bw, int(dim.bbox.cx - bw / 2)))
            fy = max(
                self.page_margin,
                min(self.height - self.page_margin - bh, int(dim.bbox.y1 - bh - s.min_gap_from_dim_px)),
            )
            _, ratio = self.compute_overlap_ratio(BBox(fx, fy, bw, bh))
            best_choice = (fx, fy, ratio > 0.0, ratio)

        bx, by, overlapping, overlap_ratio = best_choice
        box_bbox = BBox(float(bx), float(by), float(bw), float(bh))
        anchor = self.compute_anchor_point(dim.bbox, box_bbox)

        return TextBoxItem(
            id=dim.id,
            dimension_id=dim.id,
            bbox=box_bbox,
            text=self._format_initial_text(dim),
            anchor_point=anchor,
            overlapping=overlapping,
            overlap_ratio=overlap_ratio,
            manual=False,
            visible=True,
        )

    def _search_grid(
        self,
        dim: DimensionItem,
        bw: int,
        bh: int,
        radius: int,
        placed_boxes: List[BBox],
    ) -> Optional[Tuple[int, int, int, float]]:
        s = self.settings
        # Adaptive step keeps each grid fast (~40x40..70x70) even on 5000px+ A1/A0 sheets
        step = max(3, int(s.search_step_px), radius // 42)
        margin = self.page_margin

        min_x = max(margin, int(math.floor(dim.bbox.x1 - radius - bw)))
        max_x = min(self.width - margin - bw, int(math.ceil(dim.bbox.x2 + radius)))
        min_y = max(margin, int(math.floor(dim.bbox.y1 - radius - bh)))
        max_y = min(self.height - margin - bh, int(math.ceil(dim.bbox.y2 + radius)))

        if max_x < min_x or max_y < min_y:
            return None

        xs = np.arange(min_x, max_x + 1, step, dtype=np.int32)
        ys = np.arange(min_y, max_y + 1, step, dtype=np.int32)
        if xs.size == 0 or ys.size == 0:
            return None

        # 2D grids of candidate top-left coordinates
        gx, gy = np.meshgrid(xs, ys)  # shape: (ny, nx)
        gx2 = gx + bw
        gy2 = gy + bh

        # O(1) vectorized ink pixel counts inside each candidate rectangle
        strict_sum = (
            self.integral_strict[gy2, gx2]
            - self.integral_strict[gy, gx2]
            - self.integral_strict[gy2, gx]
            + self.integral_strict[gy, gx]
        )
        raw_sum = (
            self.integral_raw[gy2, gx2]
            - self.integral_raw[gy, gx2]
            - self.integral_raw[gy2, gx]
            + self.integral_raw[gy, gx]
        )

        # Mask out candidates colliding with already placed text boxes (+ padding)
        box_pad = max(2, int(s.box_padding_px))
        valid_vs_boxes = np.ones(gx.shape, dtype=bool)
        for pb in placed_boxes:
            px1 = pb.x1 - box_pad
            py1 = pb.y1 - box_pad
            px2 = pb.x2 + box_pad
            py2 = pb.y2 + box_pad
            collides = (gx < px2) & (gx2 > px1) & (gy < py2) & (gy2 > py1)
            valid_vs_boxes &= ~collides

        # Compute edge-to-edge distance from candidate box to dimension bbox
        dx_edge = np.maximum(0.0, np.maximum(dim.bbox.x1 - gx2, gx - dim.bbox.x2))
        dy_edge = np.maximum(0.0, np.maximum(dim.bbox.y1 - gy2, gy - dim.bbox.y2))
        edge_dist = np.hypot(dx_edge, dy_edge)

        # Require candidate to stay outside the dimension itself by min_gap_from_dim_px
        min_gap = float(max(2, s.min_gap_from_dim_px))
        outside_dim = edge_dist >= min_gap

        # Center-to-center vector for tie-breaking and preferred direction bias
        bcx = gx + bw * 0.5
        bcy = gy + bh * 0.5
        dcx = bcx - dim.bbox.cx
        dcy = bcy - dim.bbox.cy
        center_dist = np.hypot(dcx, dcy)

        # Preferred direction soft bias (smaller = better)
        dir_penalty = np.zeros(gx.shape, dtype=np.float32)
        pref = s.preferred_direction
        if pref == "top":
            dir_penalty = np.where(dcy < 0, 0.0, 28.0)
        elif pref == "bottom":
            dir_penalty = np.where(dcy > 0, 0.0, 28.0)
        elif pref == "right":
            dir_penalty = np.where(dcx > 0, 0.0, 28.0)
        elif pref == "left":
            dir_penalty = np.where(dcx < 0, 0.0, 28.0)
        else:
            # Slight natural preference for top/right of horizontal dims, right/left of vertical dims
            if dim.angle == 0.0:
                dir_penalty = np.where(dcy <= 0, 0.0, 4.0)
            else:
                dir_penalty = np.where(dcx >= 0, 0.0, 4.0)

        # Openness bonus from distance transform at candidate center (capped so it doesn't push far away)
        cy_idx = np.clip(bcy.astype(np.int32), 0, self.height - 1)
        cx_idx = np.clip(bcx.astype(np.int32), 0, self.width - 1)
        openness = np.minimum(self.dist_map[cy_idx, cx_idx], 32.0)

        # Base cost (lower is better): close to dimension, clean breathing room, slight direction bias
        base_cost = edge_dist * 1.0 + center_dist * 0.14 + dir_penalty - openness * 0.18

        area = float(max(1, bw * bh))

        # Tier 1: Strictly clean (0 dilated ink + 0 box collision + outside dim)
        tier1 = valid_vs_boxes & outside_dim & (strict_sum == 0)
        if np.any(tier1):
            masked_cost = np.where(tier1, base_cost, np.inf)
            best_flat = int(np.argmin(masked_cost))
            iy, ix = np.unravel_index(best_flat, gx.shape)
            return (int(gx[iy, ix]), int(gy[iy, ix]), 0, 0.0)

        # Tier 2: Zero actual drawing ink (raw_sum == 0), minimal clearance encroachment
        tier2 = valid_vs_boxes & outside_dim & (raw_sum == 0)
        if np.any(tier2):
            tier2_cost = base_cost + (strict_sum.astype(np.float32) / area) * 40.0
            masked_cost = np.where(tier2, tier2_cost, np.inf)
            best_flat = int(np.argmin(masked_cost))
            iy, ix = np.unravel_index(best_flat, gx.shape)
            return (int(gx[iy, ix]), int(gy[iy, ix]), 0, 0.0)

        # Tier 3: Minimum ink overlap while still avoiding other boxes and the dimension itself
        tier3 = valid_vs_boxes & outside_dim
        if np.any(tier3):
            overlap_frac = raw_sum.astype(np.float32) / area
            tier3_cost = overlap_frac * 2000.0 + base_cost * 0.5
            masked_cost = np.where(tier3, tier3_cost, np.inf)
            best_flat = int(np.argmin(masked_cost))
            iy, ix = np.unravel_index(best_flat, gx.shape)
            rp = int(raw_sum[iy, ix])
            return (int(gx[iy, ix]), int(gy[iy, ix]), rp, rp / area)

        return None
