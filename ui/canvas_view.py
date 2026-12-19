from __future__ import annotations

from typing import Callable, Dict, List, Optional

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QCursor,
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QFontMetrics,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PyQt6.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsLineItem,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
    QMenu,
)

from core.models import DimensionItem, PlacementSettings, TextBoxItem
from core.space_finder import EmptySpaceAnalyzer
from ui.instrument_editor import DEFAULT_INSTRUMENTS, InstrumentInputDialog


class EditableTextBoxItem(QGraphicsRectItem):
    """Interactive movable, zoom-aware resizable, double-click-editable text box."""

    HANDLE_SCREEN_PX = 14.0

    def __init__(
        self,
        tb: TextBoxItem,
        settings: PlacementSettings,
        on_moving: Callable[[TextBoxItem], None],
        on_changed: Callable[[TextBoxItem], None],
        on_selected: Callable[[int], None],
        get_instruments: Optional[Callable[[], List[str]]] = None,
        on_custom_instrument: Optional[Callable[[str], None]] = None,
    ) -> None:
        super().__init__(0.0, 0.0, tb.bbox.w, tb.bbox.h)
        self.tb = tb
        self.settings = settings
        self._on_moving = on_moving
        self._on_changed = on_changed
        self._on_selected = on_selected
        self._get_instruments = get_instruments or (lambda: list(DEFAULT_INSTRUMENTS))
        self._on_custom_instrument = on_custom_instrument

        self._resizing = False
        self._moving_mouse = False
        self._hovered = False
        self._resize_start_scene = QPointF()
        self._resize_start_size = (tb.bbox.w, tb.bbox.h)

        self.setPos(tb.bbox.x, tb.bbox.y)
        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsMovable
            | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
            | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        self.setAcceptHoverEvents(True)
        self.setZValue(30)

        self.leader_line: Optional[QGraphicsLineItem] = None
        self.leader_dot: Optional[QGraphicsEllipseItem] = None

        self._apply_style()

    def _current_zoom(self) -> float:
        scene = self.scene()
        if scene is not None:
            views = scene.views()
            if views:
                z = views[0].transform().m11()
                if z > 0.01:
                    return float(z)
        return 1.0

    def _effective_handle_size(self) -> float:
        """Return handle size in scene coordinates so it is always easy to grab at any zoom level."""
        rect = self.rect()
        zoom = self._current_zoom()
        desired_scene = self.HANDLE_SCREEN_PX / zoom
        # Cap so handle never covers more than 45% of a small box
        max_allow = max(8.0, min(rect.width() * 0.45, rect.height() * 0.45))
        return max(8.0, min(desired_scene, max_allow))

    def _apply_style(self) -> None:
        r, g, b = self.settings.border_color
        if self.tb.overlapping:
            pen_color = QColor(234, 88, 12)
            pen_style = Qt.PenStyle.DashLine
        else:
            pen_color = QColor(r, g, b)
            pen_style = Qt.PenStyle.SolidLine

        pen = QPen(pen_color, max(1.2, float(self.settings.border_width_px)), pen_style)
        pen.setCosmetic(False)
        self.setPen(pen)

        fr, fg, fb = self.settings.fill_color
        alpha = int(round(max(0.0, min(1.0, self.settings.fill_opacity)) * 255))
        self.setBrush(QBrush(QColor(fr, fg, fb, alpha)))

        tip = f"글상자 #{self.tb.id}"
        if self.tb.text:
            tip += f" : {self.tb.text}"
        if self.tb.overlapping:
            tip += f"\n(주의: 도면 형상과 약 {self.tb.overlap_ratio * 100:.1f}% 겹침 — 드래그하여 이동 가능)"
        else:
            tip += "\n(더블클릭: 측정기 입력 / 드래그: 이동 / 우하단 파란 모서리: 크기 조절)"
        self.setToolTip(tip)

    def refresh_style(self, settings: PlacementSettings) -> None:
        self.settings = settings
        self._apply_style()
        self.update()

    def _in_resize_handle(self, local_pos: QPointF) -> bool:
        rect = self.rect()
        hs = self._effective_handle_size()
        margin = max(4.0, hs * 0.35)
        return (
            rect.right() - hs <= local_pos.x() <= rect.right() + margin
            and rect.bottom() - hs <= local_pos.y() <= rect.bottom() + margin
        )

    def hoverEnterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event) -> None:
        self._hovered = False
        self.unsetCursor()
        self.update()
        super().hoverLeaveEvent(event)

    def hoverMoveEvent(self, event) -> None:
        if self._in_resize_handle(event.pos()):
            self.setCursor(QCursor(Qt.CursorShape.SizeFDiagCursor))
        else:
            self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor))
        super().hoverMoveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._in_resize_handle(event.pos()):
            self._resizing = True
            self.setSelected(True)
            self._resize_start_scene = event.scenePos()
            self._resize_start_size = (self.rect().width(), self.rect().height())
            self.setCursor(QCursor(Qt.CursorShape.SizeFDiagCursor))
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._moving_mouse = True
            self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._resizing:
            delta = event.scenePos() - self._resize_start_scene
            new_w = max(28.0, self._resize_start_size[0] + delta.x())
            new_h = max(18.0, self._resize_start_size[1] + delta.y())
            self.prepareGeometryChange()
            self.setRect(0.0, 0.0, new_w, new_h)
            self.tb.bbox.w = float(new_w)
            self.tb.bbox.h = float(new_h)
            # Lightweight leader update only during drag (zero lag)
            self._on_moving(self.tb)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._resizing:
            self._resizing = False
            self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor))
            self._on_changed(self.tb)
            event.accept()
            return
        was_moving = self._moving_mouse
        self._moving_mouse = False
        self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor))
        super().mouseReleaseEvent(event)
        if was_moving:
            self._on_changed(self.tb)

    def mouseDoubleClickEvent(self, event) -> None:
        parent_widget = None
        if self.scene() and self.scene().views():
            parent_widget = self.scene().views()[0]
        dlg = InstrumentInputDialog(
            box_id=self.tb.id,
            current_text=self.tb.text,
            instruments=self._get_instruments(),
            parent=parent_widget,
        )
        if dlg.exec() == InstrumentInputDialog.DialogCode.Accepted:
            new_text = dlg.selected_text()
            self.tb.text = new_text
            if new_text and self._on_custom_instrument is not None:
                self._on_custom_instrument(new_text)
            self._apply_style()
            self.update()
            self._on_changed(self.tb)
        event.accept()

    def itemChange(self, change: QGraphicsItem.GraphicsItemChange, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            pos = self.pos()
            self.tb.bbox.x = float(pos.x())
            self.tb.bbox.y = float(pos.y())
            # Keep drag silky smooth: only move leader line here; full overlap/table sync happens on release
            self._on_moving(self.tb)
        elif change == QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged:
            if bool(value):
                self._on_selected(self.tb.id)
        return super().itemChange(change, value)

    def paint(self, painter: QPainter, option, widget=None) -> None:
        rect = self.rect()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(self.brush())
        painter.setPen(self.pen())
        painter.drawRect(rect)

        # Selection outline + zoom-aware bottom-right resize handle (visible on hover OR selection!)
        if self.isSelected() or self._hovered:
            if self.isSelected():
                sel_pen = QPen(QColor(37, 99, 235), 2.0, Qt.PenStyle.DashLine)
                sel_pen.setCosmetic(True)
                painter.setPen(sel_pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(rect.adjusted(-2, -2, 2, 2))

            hs = self._effective_handle_size()
            handle_rect = QRectF(rect.right() - hs, rect.bottom() - hs, hs, hs)
            h_pen = QPen(QColor(255, 255, 255), 1.0)
            h_pen.setCosmetic(True)
            painter.setPen(h_pen)
            handle_col = QColor(37, 99, 235) if self.isSelected() else QColor(37, 99, 235, 175)
            painter.setBrush(QBrush(handle_col))
            painter.drawRect(handle_rect)

        if self.tb.text:
            tr, tg, tb_col = self.settings.text_color
            painter.setPen(QPen(QColor(tr, tg, tb_col)))
            font = QFont("Malgun Gothic")
            if self.settings.match_drawing_font_size and self.settings.effective_char_px > 0.0:
                # Cap-height of Malgun Gothic is ~0.78 * em-size, so multiply by 1.26 to match drawing ink height 1:1
                target_px = int(round(self.settings.effective_char_px * 1.26))
                pixel_size = max(9, min(target_px, int(round(rect.height() * 0.82))))
            else:
                pixel_size = max(
                    10, int(round(min(rect.height() * 0.76, self.settings.font_size_pt * 1.45)))
                )
            font.setPixelSize(pixel_size)
            # Shrink gently if text is wider than box width
            avail_w = max(8.0, rect.width() - 8.0)
            while pixel_size > 9 and QFontMetrics(font).horizontalAdvance(self.tb.text) > avail_w:
                pixel_size -= 1
                font.setPixelSize(pixel_size)
            painter.setFont(font)
            painter.drawText(
                rect.adjusted(3, 1, -3, -1),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextSingleLine,
                self.tb.text,
            )


class DrawingCanvasView(QGraphicsView):
    """Zoomable, pannable CAD drawing canvas with interactive text boxes."""

    file_dropped = pyqtSignal(str)
    box_selected = pyqtSignal(int)  # text_box.id
    box_modified = pyqtSignal(int)  # text_box.id
    box_deleted = pyqtSignal(int)  # text_box.id
    manual_box_requested = pyqtSignal(float, float, bool)  # x, y, keep_add_mode (Shift held)
    smart_box_at_point_requested = pyqtSignal(float, float)  # x, y -> auto empty space + leader
    dim_add_box_requested = pyqtSignal(int)  # dim_id -> add/restore box for this detected dim
    dim_delete_box_requested = pyqtSignal(int)  # dim_id -> delete box linked to this dim
    box_reoptimize_requested = pyqtSignal(int)  # box_id -> re-find clean spot for this box
    add_box_mode_changed = pyqtSignal(bool)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        self.setRenderHints(
            QPainter.RenderHint.Antialiasing
            | QPainter.RenderHint.SmoothPixmapTransform
            | QPainter.RenderHint.TextAntialiasing
        )
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        # SmartViewportUpdate avoids redrawing the entire 5000px sheet on every 1px box drag
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.SmartViewportUpdate)
        self.setOptimizationFlag(QGraphicsView.OptimizationFlag.DontAdjustForAntialiasing, True)
        self.setBackgroundBrush(QBrush(QColor(42, 46, 54)))
        self.setAcceptDrops(True)

        self._image_item: Optional[QGraphicsPixmapItem] = None
        self._mask_item: Optional[QGraphicsPixmapItem] = None
        self._dim_items: List[QGraphicsItem] = []
        self._box_items: Dict[int, EditableTextBoxItem] = {}
        self._dim_map: Dict[int, DimensionItem] = {}
        self._analyzer: Optional[EmptySpaceAnalyzer] = None
        self._settings = PlacementSettings()
        self._get_instruments: Callable[[], List[str]] = lambda: list(DEFAULT_INSTRUMENTS)
        self._on_custom_instrument: Optional[Callable[[str], None]] = None

        self._show_dims = True
        self._show_leaders = True
        self._show_mask = False
        self._add_box_mode = False
        self._panning = False
        self._pan_start = QPointF()
        self._right_press_pos: Optional[QPointF] = None
        self._right_dragged = False
        self._zoom_factor = 1.0

    def set_instrument_callbacks(
        self,
        get_instruments: Callable[[], List[str]],
        on_custom_instrument: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._get_instruments = get_instruments
        self._on_custom_instrument = on_custom_instrument

    def set_add_box_mode(self, enabled: bool) -> None:
        if self._add_box_mode == enabled:
            return
        self._add_box_mode = enabled
        if enabled:
            self.setCursor(QCursor(Qt.CursorShape.CrossCursor))
        else:
            self.unsetCursor()
        self.add_box_mode_changed.emit(enabled)

    def set_show_dimensions(self, show: bool) -> None:
        self._show_dims = show
        for it in self._dim_items:
            it.setVisible(show)

    def set_show_leaders(self, show: bool) -> None:
        self._show_leaders = show
        for item in self._box_items.values():
            if item.leader_line is not None:
                item.leader_line.setVisible(show and item.isVisible())
            if item.leader_dot is not None:
                item.leader_dot.setVisible(show and item.isVisible())

    def set_show_mask(self, show: bool) -> None:
        self._show_mask = show
        if show and self._mask_item is None and self._analyzer is not None:
            self._build_mask_pixmap_item()
        if self._mask_item is not None:
            self._mask_item.setVisible(show)

    def set_image(self, image_bgr: np.ndarray, fit: bool = True) -> None:
        self._scene.clear()
        self._image_item = None
        self._mask_item = None
        self._dim_items.clear()
        self._box_items.clear()
        self._dim_map.clear()

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg)

        self._image_item = self._scene.addPixmap(pix)
        self._image_item.setZValue(0)
        self._image_item.setCacheMode(QGraphicsItem.CacheMode.DeviceCoordinateCache)
        self._scene.setSceneRect(0, 0, w, h)

        if fit:
            self.fit_to_view()

    def set_occupancy_mask(self, analyzer: Optional[EmptySpaceAnalyzer]) -> None:
        """Store analyzer reference and build mask pixmap lazily only when mask overlay is enabled."""
        self._analyzer = analyzer
        if self._mask_item is not None:
            self._scene.removeItem(self._mask_item)
            self._mask_item = None

        if analyzer is not None and self._show_mask:
            self._build_mask_pixmap_item()

    def _build_mask_pixmap_item(self) -> None:
        if self._analyzer is None:
            return
        rgba = self._analyzer.get_overlay_mask_rgba()
        h, w, _ = rgba.shape
        qimg = QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
        pix = QPixmap.fromImage(qimg)
        self._mask_item = self._scene.addPixmap(pix)
        self._mask_item.setZValue(5)
        self._mask_item.setVisible(self._show_mask)

    def set_overlays(
        self,
        dimensions: List[DimensionItem],
        text_boxes: List[TextBoxItem],
        settings: PlacementSettings,
    ) -> None:
        self._settings = settings

        for it in self._dim_items:
            self._scene.removeItem(it)
        self._dim_items.clear()

        for box_item in self._box_items.values():
            if box_item.leader_line is not None:
                self._scene.removeItem(box_item.leader_line)
            if box_item.leader_dot is not None:
                self._scene.removeItem(box_item.leader_dot)
            self._scene.removeItem(box_item)
        self._box_items.clear()

        self._dim_map = {d.id: d for d in dimensions}

        cat_colors = {
            "치수": QColor(37, 99, 235),
            "탭": QColor(147, 51, 234),
            "탭깊이": QColor(192, 38, 211),
            "R값": QColor(13, 148, 136),
            "C값": QColor(2, 132, 199),
            "기하공차": QColor(217, 119, 6),
        }
        for dim in dimensions:
            b = dim.bbox
            color = cat_colors.get(dim.category, QColor(37, 99, 235)) if dim.enabled else QColor(148, 163, 184)
            pen = QPen(color, 1.5, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            fill = QBrush(QColor(color.red(), color.green(), color.blue(), 34))
            rect_item = self._scene.addRect(b.x1, b.y1, b.w, b.h, pen, fill)
            rect_item.setZValue(15)
            rect_item.setData(0, "dim")
            rect_item.setData(1, dim.id)
            rect_item.setVisible(self._show_dims)
            rect_item.setToolTip(
                f"[{dim.category}] #{dim.id}: {dim.text}\n"
                f"인식방식: {'PDF 텍스트' if dim.source == 'pdf_text' else 'OCR'} "
                f"(신뢰도 {dim.confidence * 100:.0f}%)"
            )
            self._dim_items.append(rect_item)

            badge = QGraphicsSimpleTextItem(f"#{dim.id}")
            badge_font = QFont("Malgun Gothic")
            badge_font.setPixelSize(max(10, int(min(14, max(10, b.h * 0.45)))))
            badge_font.setBold(True)
            badge.setFont(badge_font)
            badge.setBrush(QBrush(color))
            badge.setPos(b.x1, max(0.0, b.y1 - 15.0))
            badge.setZValue(16)
            badge.setVisible(self._show_dims)
            self._scene.addItem(badge)
            self._dim_items.append(badge)

        for tb in text_boxes:
            self._add_box_item(tb)

    def add_single_box_overlay(self, tb: TextBoxItem) -> None:
        """Fast incremental add of one box without rebuilding the whole scene."""
        self._add_box_item(tb)

    def remove_single_box_overlay(self, box_id: int) -> None:
        """Fast incremental removal of one box without rebuilding the whole scene."""
        item = self._box_items.pop(box_id, None)
        if item is None:
            return
        if item.leader_line is not None:
            self._scene.removeItem(item.leader_line)
        if item.leader_dot is not None:
            self._scene.removeItem(item.leader_dot)
        self._scene.removeItem(item)

    def _add_box_item(self, tb: TextBoxItem) -> None:
        item = EditableTextBoxItem(
            tb=tb,
            settings=self._settings,
            on_moving=self._handle_box_moving,
            on_changed=self._handle_box_geometry_changed,
            on_selected=self._handle_box_selected,
            get_instruments=self._get_instruments,
            on_custom_instrument=self._on_custom_instrument,
        )
        item.setVisible(tb.visible)
        self._scene.addItem(item)
        self._box_items[tb.id] = item
        self._update_leader_for_item(item)

    def _update_leader_for_item(self, item: EditableTextBoxItem) -> None:
        tb = item.tb
        dim = self._dim_map.get(tb.dimension_id) if tb.dimension_id is not None else None

        if dim is None:
            if item.leader_line is not None:
                self._scene.removeItem(item.leader_line)
                item.leader_line = None
            if item.leader_dot is not None:
                self._scene.removeItem(item.leader_dot)
                item.leader_dot = None
            return

        p1, p2 = EmptySpaceAnalyzer.compute_leader_endpoints(dim.bbox, tb.bbox)
        r, g, b = self._settings.border_color
        line_col = QColor(234, 88, 12, 200) if tb.overlapping else QColor(r, g, b, 200)
        pen = QPen(line_col, max(1.2, float(self._settings.border_width_px) * 0.9))

        if item.leader_line is None:
            item.leader_line = self._scene.addLine(p1[0], p1[1], p2[0], p2[1], pen)
            item.leader_line.setZValue(22)
        else:
            item.leader_line.setLine(p1[0], p1[1], p2[0], p2[1])
            item.leader_line.setPen(pen)

        dot_r = max(2.2, float(self._settings.border_width_px) * 1.4)
        if item.leader_dot is None:
            item.leader_dot = self._scene.addEllipse(
                p1[0] - dot_r,
                p1[1] - dot_r,
                dot_r * 2,
                dot_r * 2,
                QPen(Qt.PenStyle.NoPen),
                QBrush(line_col),
            )
            item.leader_dot.setZValue(23)
        else:
            item.leader_dot.setRect(p1[0] - dot_r, p1[1] - dot_r, dot_r * 2, dot_r * 2)
            item.leader_dot.setBrush(QBrush(line_col))

        visible = self._show_leaders and self._settings.show_leader_line and tb.visible
        item.leader_line.setVisible(visible)
        item.leader_dot.setVisible(visible)

    def _handle_box_moving(self, tb: TextBoxItem) -> None:
        item = self._box_items.get(tb.id)
        if item is not None:
            self._update_leader_for_item(item)

    def _handle_box_geometry_changed(self, tb: TextBoxItem) -> None:
        if self._analyzer is not None:
            raw_pix, ratio = self._analyzer.compute_overlap_ratio(tb.bbox)
            tb.overlapping = raw_pix > 0
            tb.overlap_ratio = ratio

        item = self._box_items.get(tb.id)
        if item is not None:
            item.refresh_style(self._settings)
            self._update_leader_for_item(item)

        self.box_modified.emit(tb.id)

    def _handle_box_selected(self, box_id: int) -> None:
        self.box_selected.emit(box_id)

    def focus_on_box(self, box_id: int) -> None:
        item = self._box_items.get(box_id)
        if item is None:
            return
        self._scene.clearSelection()
        item.setSelected(True)
        self.centerOn(item)

    def update_box_item(self, tb: TextBoxItem) -> None:
        item = self._box_items.get(tb.id)
        if item is None:
            return
        item.tb = tb
        item.setVisible(tb.visible)
        item.setPos(tb.bbox.x, tb.bbox.y)
        item.setRect(0.0, 0.0, tb.bbox.w, tb.bbox.h)
        item.refresh_style(self._settings)
        self._update_leader_for_item(item)

    def refresh_all_styles(self, settings: PlacementSettings) -> None:
        self._settings = settings
        for item in self._box_items.values():
            item.refresh_style(settings)
            self._update_leader_for_item(item)

    def fit_to_view(self) -> None:
        if self._image_item is None:
            return
        self.resetTransform()
        self.fitInView(self._image_item, Qt.AspectRatioMode.KeepAspectRatio)
        self._zoom_factor = self.transform().m11()

    def zoom_in(self) -> None:
        self._apply_zoom(1.22)

    def zoom_out(self) -> None:
        self._apply_zoom(1.0 / 1.22)

    def _apply_zoom(self, factor: float) -> None:
        new_zoom = self._zoom_factor * factor
        if new_zoom < 0.05 or new_zoom > 20.0:
            return
        self.scale(factor, factor)
        self._zoom_factor = new_zoom

    def wheelEvent(self, event: QWheelEvent) -> None:
        if event.angleDelta().y() > 0:
            self._apply_zoom(1.16)
        else:
            self._apply_zoom(1.0 / 1.16)
        event.accept()

    def _find_editable_box_at(self, viewport_pos) -> Optional[EditableTextBoxItem]:
        for it in self.items(viewport_pos):
            if isinstance(it, EditableTextBoxItem):
                return it
        return None

    def _find_dim_id_at(self, viewport_pos, scene_pos: QPointF) -> Optional[int]:
        # 1. Check visible dimension rect items under cursor
        for it in self.items(viewport_pos):
            if it.data(0) == "dim":
                return int(it.data(1))
        # 2. Even if dimension highlights are hidden, check if scene_pos falls inside a detected dim bbox
        for dim_id, dim in self._dim_map.items():
            b = dim.bbox
            if (b.x1 - 6.0) <= scene_pos.x() <= (b.x2 + 6.0) and (b.y1 - 6.0) <= scene_pos.y() <= (b.y2 + 6.0):
                return dim_id
        return None

    def _find_box_for_dim(self, dim_id: int) -> Optional[EditableTextBoxItem]:
        for item in self._box_items.values():
            if item.tb.dimension_id == dim_id:
                return item
        return None

    def _show_context_menu(self, global_pos, viewport_pos) -> None:
        if self._image_item is None:
            return
        scene_pos = self.mapToScene(viewport_pos)
        if not self._image_item.boundingRect().contains(scene_pos):
            return

        box_under = self._find_editable_box_at(viewport_pos)
        dim_id = self._find_dim_id_at(viewport_pos, scene_pos)

        menu = QMenu(self)

        if box_under is not None:
            tb = box_under.tb
            self._scene.clearSelection()
            box_under.setSelected(True)

            act_edit = menu.addAction(f"✏ 글상자 #{tb.id} 측정기 입력 / 수정")
            act_reopt = None
            if tb.dimension_id is not None:
                act_reopt = menu.addAction("🔄 이 글상자 빈 공간으로 재탐색")
            menu.addSeparator()
            act_del = menu.addAction(f"🗑 글상자 #{tb.id} 삭제")

            chosen = menu.exec(global_pos)
            if chosen is None:
                return
            if chosen == act_edit:
                dlg = InstrumentInputDialog(
                    box_id=tb.id,
                    current_text=tb.text,
                    instruments=self._get_instruments(),
                    parent=self,
                )
                if dlg.exec() == InstrumentInputDialog.DialogCode.Accepted:
                    tb.text = dlg.selected_text()
                    box_under.refresh_style(self._settings)
                    self._handle_box_geometry_changed(tb)
            elif act_reopt is not None and chosen == act_reopt:
                self.box_reoptimize_requested.emit(tb.id)
            elif chosen == act_del:
                self.box_deleted.emit(tb.id)
            return

        if dim_id is not None:
            dim = self._dim_map[dim_id]
            linked_box = self._find_box_for_dim(dim_id)
            header = menu.addAction(f"[{dim.category}] #{dim.id} : {dim.text}")
            header.setEnabled(False)
            menu.addSeparator()

            if linked_box is not None and linked_box.tb.visible:
                act_edit = menu.addAction("✏ 연결된 글상자 측정기 입력")
                act_reopt = menu.addAction("🔄 이 치수 글상자 빈 공간 재탐색")
                act_del = menu.addAction("🗑 이 치수의 글상자 삭제")
                menu.addSeparator()
                act_add_here = menu.addAction("➕ 이 위치에 추가 글상자 생성 (지시선 없음)")

                chosen = menu.exec(global_pos)
                if chosen is None:
                    return
                if chosen == act_edit:
                    tb = linked_box.tb
                    dlg = InstrumentInputDialog(
                        box_id=tb.id,
                        current_text=tb.text,
                        instruments=self._get_instruments(),
                        parent=self,
                    )
                    if dlg.exec() == InstrumentInputDialog.DialogCode.Accepted:
                        tb.text = dlg.selected_text()
                        linked_box.refresh_style(self._settings)
                        self._handle_box_geometry_changed(tb)
                elif chosen == act_reopt:
                    self.box_reoptimize_requested.emit(linked_box.tb.id)
                elif chosen == act_del:
                    self.dim_delete_box_requested.emit(dim_id)
                elif chosen == act_add_here:
                    self.manual_box_requested.emit(float(scene_pos.x()), float(scene_pos.y()), False)
            else:
                act_add_dim = menu.addAction("➕ 이 치수에 글상자 추가 (빈 공간 자동 배치)")
                act_add_here = menu.addAction("➕ 이 위치에 글상자 바로 추가")
                chosen = menu.exec(global_pos)
                if chosen == act_add_dim:
                    self.dim_add_box_requested.emit(dim_id)
                elif chosen == act_add_here:
                    self.manual_box_requested.emit(float(scene_pos.x()), float(scene_pos.y()), False)
            return

        # Right-clicked on an undetected text/dimension or empty drawing area
        act_smart = menu.addAction("➕ 이 글자에 글상자 추가 (근처 빈 공간 + 지시선 자동 연결)")
        act_here = menu.addAction("➕ 바로 이 위치에 글상자 추가 (지시선 없음)")
        chosen = menu.exec(global_pos)
        if chosen == act_smart:
            self.smart_box_at_point_requested.emit(float(scene_pos.x()), float(scene_pos.y()))
        elif chosen == act_here:
            self.manual_box_requested.emit(float(scene_pos.x()), float(scene_pos.y()), False)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        box_under = self._find_editable_box_at(event.pos())

        # Right button: short click -> context menu; drag >= 5px -> pan canvas
        if event.button() == Qt.MouseButton.RightButton:
            self._right_press_pos = event.position()
            self._right_dragged = False
            self._panning = True
            self._pan_start = event.position()
            event.accept()
            return

        # If clicking an existing text box with left button, ALWAYS allow selecting/moving/resizing it
        # even if add-box mode was left enabled!
        if event.button() == Qt.MouseButton.LeftButton and box_under is not None:
            super().mousePressEvent(event)
            return

        if self._add_box_mode and event.button() == Qt.MouseButton.LeftButton:
            scene_pos = self.mapToScene(event.pos())
            if self._image_item is not None and self._image_item.boundingRect().contains(scene_pos):
                keep_mode = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
                self.manual_box_requested.emit(float(scene_pos.x()), float(scene_pos.y()), keep_mode)
                if not keep_mode:
                    self.set_add_box_mode(False)
                event.accept()
                return

        # Pan with middle button or left click on empty background
        if event.button() == Qt.MouseButton.MiddleButton or (
            event.button() == Qt.MouseButton.LeftButton and box_under is None and not self._add_box_mode
        ):
            self._panning = True
            self._pan_start = event.position()
            self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
            if box_under is None:
                self._scene.clearSelection()
            event.accept()
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._panning:
            delta = event.position() - self._pan_start
            if self._right_press_pos is not None and not self._right_dragged:
                total_move = event.position() - self._right_press_pos
                if abs(total_move.x()) + abs(total_move.y()) < 5.0:
                    event.accept()
                    return
                self._right_dragged = True
                self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
            self._pan_start = event.position()
            self.horizontalScrollBar().setValue(
                int(self.horizontalScrollBar().value() - delta.x())
            )
            self.verticalScrollBar().setValue(
                int(self.verticalScrollBar().value() - delta.y())
            )
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.RightButton and self._right_press_pos is not None:
            was_drag = self._right_dragged
            self._right_press_pos = None
            self._right_dragged = False
            self._panning = False
            if self._add_box_mode:
                self.setCursor(QCursor(Qt.CursorShape.CrossCursor))
            else:
                self.unsetCursor()
            if not was_drag:
                self._show_context_menu(event.globalPosition().toPoint(), event.pos())
            event.accept()
            return

        if self._panning:
            self._panning = False
            if self._add_box_mode:
                self.setCursor(QCursor(Qt.CursorShape.CrossCursor))
            else:
                self.unsetCursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Delete:
            selected = [
                it for it in self._scene.selectedItems() if isinstance(it, EditableTextBoxItem)
            ]
            for it in selected:
                self.box_deleted.emit(it.tb.id)
            if selected:
                event.accept()
                return
        elif event.key() == Qt.Key.Key_Escape and self._add_box_mode:
            self.set_add_box_mode(False)
            event.accept()
            return
        super().keyPressEvent(event)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                local = url.toLocalFile().lower()
                if local.endswith((".tif", ".tiff", ".pdf")):
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dragMoveEvent(self, event) -> None:
        event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                local = url.toLocalFile()
                if local.lower().endswith((".tif", ".tiff", ".pdf")):
                    self.file_dropped.emit(local)
                    event.acceptProposedAction()
                    return
        event.ignore()
