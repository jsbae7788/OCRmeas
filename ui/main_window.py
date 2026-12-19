from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from typing import Dict, List, Optional, Tuple

from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QAction, QColor, QFont, QKeySequence
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from core.device_manager import resolve_compute_device
from core.dimension_detector import DimensionDetector
from core.document_loader import SUPPORTED_EXTENSIONS, DrawingDocument
from core.exporter import (
    export_flattened_png,
    export_flattened_tif,
    export_pdf_with_annotations,
    load_project_json,
    save_project_json,
)
from core.models import BBox, DetectionSettings, DimensionItem, PlacementSettings, TextBoxItem
from core.space_finder import EmptySpaceAnalyzer
from ui.canvas_view import DrawingCanvasView
from ui.instrument_editor import DEFAULT_INSTRUMENTS, InstrumentComboDelegate


class AnalysisWorker(QThread):
    """Background worker that detects dimensions and places text boxes on empty spaces."""

    progress = pyqtSignal(int, str)
    page_done = pyqtSignal(int, list, list, object)  # page_idx, dims, boxes, analyzer
    finished_all = pyqtSignal(bool, str)  # ok, message

    def __init__(
        self,
        doc: DrawingDocument,
        page_indices: List[int],
        det_settings: DetectionSettings,
        place_settings: PlacementSettings,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.doc = doc
        self.page_indices = page_indices
        self.det_settings = det_settings
        self.place_settings = place_settings
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            detector = DimensionDetector()
            total_pages = max(1, len(self.page_indices))
            total_dims = 0
            total_clean = 0

            for idx, p_idx in enumerate(self.page_indices):
                if self._cancelled:
                    self.finished_all.emit(False, "사용자가 작업을 취소했습니다.")
                    return

                loaded = self.doc.get_page(p_idx)
                base_pct = int(100 * idx / total_pages)
                span_pct = max(1, int(100 / total_pages))

                def det_cb(p: int, msg: str, _b=base_pct, _s=span_pct, _pi=p_idx) -> None:
                    overall = _b + int(_s * 0.78 * (p / 100.0))
                    self.progress.emit(min(99, overall), f"[페이지 {_pi + 1}] {msg}")

                dims = detector.detect(
                    self.doc,
                    loaded,
                    self.det_settings,
                    progress_cb=det_cb,
                    cancel_check=lambda: self._cancelled,
                )
                if self._cancelled:
                    self.finished_all.emit(False, "사용자가 작업을 취소했습니다.")
                    return

                self.progress.emit(
                    min(99, base_pct + int(span_pct * 0.82)),
                    f"[페이지 {p_idx + 1}] 도면 형상 분석 및 빈 공간 탐색 중...",
                )
                analyzer = EmptySpaceAnalyzer(loaded.image_bgr, dims, self.place_settings)

                def place_cb(p: int, msg: str, _b=base_pct, _s=span_pct, _pi=p_idx) -> None:
                    overall = _b + int(_s * (0.82 + 0.18 * (p / 100.0)))
                    self.progress.emit(min(99, overall), f"[페이지 {_pi + 1}] {msg}")

                boxes = analyzer.place_all(progress_cb=place_cb)
                total_dims += len(dims)
                total_clean += sum(1 for b in boxes if not b.overlapping)

                self.page_done.emit(p_idx, dims, boxes, analyzer)

            self.progress.emit(100, "완료")
            self.finished_all.emit(
                True,
                f"분석 완료: 총 치수 {total_dims}개 인식, 깨끗한 빈 공간 배치 {total_clean}/{total_dims}개",
            )
        except Exception as exc:
            self.finished_all.emit(False, f"분석 중 오류 발생: {exc}")


class BatchWorker(QThread):
    """Background worker for batch-processing a folder of TIF/PDF drawings."""

    progress = pyqtSignal(int, str)
    finished_batch = pyqtSignal(bool, str)

    def __init__(
        self,
        input_files: List[str],
        output_dir: str,
        det_settings: DetectionSettings,
        place_settings: PlacementSettings,
        editable_pdf: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.input_files = input_files
        self.output_dir = output_dir
        self.det_settings = det_settings
        self.place_settings = place_settings
        self.editable_pdf = editable_pdf
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        detector = DimensionDetector()
        total = max(1, len(self.input_files))
        succeeded = 0
        failed: List[str] = []

        for f_idx, fpath in enumerate(self.input_files):
            if self._cancelled:
                self.finished_batch.emit(
                    False, f"일괄 처리 취소됨 (완료 {succeeded}/{len(self.input_files)})"
                )
                return

            fname = os.path.basename(fpath)
            stem = os.path.splitext(fname)[0]
            out_pdf = os.path.join(self.output_dir, f"{stem}_boxes.pdf")

            self.progress.emit(
                int(100 * f_idx / total),
                f"일괄 처리 ({f_idx + 1}/{len(self.input_files)}): {fname}",
            )
            try:
                with DrawingDocument(fpath, pdf_dpi=self.det_settings.pdf_render_dpi) as doc:
                    pages_dims: Dict[int, List[DimensionItem]] = {}
                    pages_boxes: Dict[int, List[TextBoxItem]] = {}
                    for p_idx in range(doc.page_count):
                        if self._cancelled:
                            break
                        loaded = doc.get_page(p_idx)
                        dims = detector.detect(
                            doc,
                            loaded,
                            self.det_settings,
                            cancel_check=lambda: self._cancelled,
                        )
                        analyzer = EmptySpaceAnalyzer(loaded.image_bgr, dims, self.place_settings)
                        boxes = analyzer.place_all()
                        pages_dims[p_idx] = dims
                        pages_boxes[p_idx] = boxes

                    if not self._cancelled:
                        export_pdf_with_annotations(
                            doc,
                            pages_dims,
                            pages_boxes,
                            self.place_settings,
                            out_pdf,
                            editable_annotations=self.editable_pdf,
                        )
                        succeeded += 1
            except Exception as exc:
                failed.append(f"{fname}: {exc}")

        self.progress.emit(100, "일괄 처리 완료")
        msg = f"일괄 처리 완료: {succeeded}/{len(self.input_files)}개 저장됨\n저장 위치: {self.output_dir}"
        if failed:
            msg += "\n\n실패 항목:\n" + "\n".join(failed[:5])
        self.finished_batch.emit(len(failed) == 0, msg)


class MainWindow(QMainWindow):
    """Main application window for OCRmeas."""

    def __init__(self, initial_file: Optional[str] = None) -> None:
        super().__init__()
        self.setWindowTitle("OCRmeas — 도면 치수 인식 및 빈 공간 글상자 자동 생성기")
        self.resize(1440, 900)

        self.doc: Optional[DrawingDocument] = None
        self.current_page_idx: int = 0
        self.pages_dims: Dict[int, List[DimensionItem]] = {}
        self.pages_boxes: Dict[int, List[TextBoxItem]] = {}
        self.pages_analyzers: Dict[int, EmptySpaceAnalyzer] = {}
        self.pages_char_px: Dict[int, float] = {}

        self.det_settings = DetectionSettings()
        self.place_settings = PlacementSettings()
        self.instruments: List[str] = self._load_instruments_list()

        self._worker: Optional[AnalysisWorker] = None
        self._batch_worker: Optional[BatchWorker] = None
        self._updating_table = False

        self._build_ui()
        self._apply_stylesheet()

        if initial_file and os.path.isfile(initial_file):
            self.open_file(initial_file)

    # ------------------------------------------------------------------ UI Build
    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(6, 6, 6, 6)
        root_layout.setSpacing(6)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        root_layout.addWidget(splitter)

        # Left: Drawing canvas + page nav bar
        left_container = QWidget(self)
        left_layout = QVBoxLayout(left_container)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(4)

        self.canvas = DrawingCanvasView(self)
        self.canvas.set_instrument_callbacks(self._get_instruments, None)
        self.canvas.file_dropped.connect(self.open_file)
        self.canvas.box_selected.connect(self._on_canvas_box_selected)
        self.canvas.box_modified.connect(self._on_canvas_box_modified)
        self.canvas.box_deleted.connect(self._on_delete_box_by_id)
        self.canvas.manual_box_requested.connect(self._on_manual_box_add)
        self.canvas.smart_box_at_point_requested.connect(self._on_smart_box_at_point)
        self.canvas.dim_add_box_requested.connect(self._on_dim_add_box)
        self.canvas.dim_delete_box_requested.connect(self._on_dim_delete_box)
        self.canvas.box_reoptimize_requested.connect(self._reoptimize_box_by_id)
        self.canvas.add_box_mode_changed.connect(self._on_canvas_add_mode_changed)
        left_layout.addWidget(self.canvas, 1)

        # Build toolbar after canvas exists so toolbar actions can connect to canvas
        self._build_toolbar()

        # Bottom navigation & hint bar under canvas
        nav_bar = QWidget(self)
        nav_layout = QHBoxLayout(nav_bar)
        nav_layout.setContentsMargins(4, 2, 4, 2)

        self.btn_prev_page = QPushButton("◀ 이전 페이지")
        self.btn_prev_page.clicked.connect(self._prev_page)
        self.btn_prev_page.setEnabled(False)

        self.lbl_page_info = QLabel("파일을 열어주세요 (.tif / .pdf 드래그 앤 드롭 가능)")
        self.lbl_page_info.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.btn_next_page = QPushButton("다음 페이지 ▶")
        self.btn_next_page.clicked.connect(self._next_page)
        self.btn_next_page.setEnabled(False)

        nav_layout.addWidget(self.btn_prev_page)
        nav_layout.addWidget(self.lbl_page_info, 1)
        nav_layout.addWidget(self.btn_next_page)
        left_layout.addWidget(nav_bar)

        splitter.addWidget(left_container)

        # Right: Control tabs (List + Settings)
        right_tabs = QTabWidget(self)
        right_tabs.setMinimumWidth(360)
        right_tabs.setMaximumWidth(520)

        right_tabs.addTab(self._build_list_tab(), "치수 / 글상자 목록")
        right_tabs.addTab(self._build_settings_tab(), "인식 / 배치 설정")

        splitter.addWidget(right_tabs)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([1020, 400])

        # Status bar with progress bar and cancel button
        status = QStatusBar(self)
        self.setStatusBar(status)

        self.lbl_status = QLabel("준비 완료 — TIF 또는 PDF 도면 파일을 열어주세요.")
        status.addWidget(self.lbl_status, 1)

        dev_info = resolve_compute_device(self.det_settings.device)
        self.lbl_device = QLabel(f"  연산장치: {dev_info.summary}  ")
        self.lbl_device.setStyleSheet(
            "color: #0f766e; font-weight: bold;" if dev_info.use_gpu else "color: #475569;"
        )
        status.addPermanentWidget(self.lbl_device)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setMaximumWidth(220)
        self.progress_bar.setVisible(False)
        status.addPermanentWidget(self.progress_bar)

        self.btn_cancel = QPushButton("취소")
        self.btn_cancel.setVisible(False)
        self.btn_cancel.clicked.connect(self._cancel_running_task)
        status.addPermanentWidget(self.btn_cancel)

    def _build_toolbar(self) -> None:
        tb = QToolBar("메인 툴바", self)
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.addToolBar(tb)

        self.act_open = QAction("📂 도면 열기", self)
        self.act_open.setShortcut(QKeySequence.StandardKey.Open)
        self.act_open.setToolTip("TIF 또는 PDF 도면 파일 열기 (Ctrl+O)")
        self.act_open.triggered.connect(self._prompt_open_file)
        tb.addAction(self.act_open)

        self.act_batch = QAction("📁 폴더 일괄처리", self)
        self.act_batch.setToolTip("폴더 안의 모든 TIF/PDF 도면에 글상자를 자동 생성하여 PDF로 저장")
        self.act_batch.triggered.connect(self._run_batch_folder)
        tb.addAction(self.act_batch)

        tb.addSeparator()

        self.act_analyze = QAction("✨ 자동 인식 & 글상자 생성", self)
        self.act_analyze.setShortcut("F5")
        self.act_analyze.setToolTip("도면 치수를 인식하고 형상을 가리지 않는 빈 공간에 글상자를 자동 배치 (F5)")
        self.act_analyze.triggered.connect(self._run_analysis_current_page)
        tb.addAction(self.act_analyze)

        self.act_analyze_all = QAction("📑 전체 페이지 분석", self)
        self.act_analyze_all.setToolTip("멀티페이지 TIF/PDF의 모든 페이지에 대해 자동 인식 및 글상자 배치")
        self.act_analyze_all.triggered.connect(self._run_analysis_all_pages)
        tb.addAction(self.act_analyze_all)

        self.act_repace = QAction("🔄 글상자 재배치", self)
        self.act_repace.setToolTip("인식된 치수는 유지하고 현재 배치 설정으로 빈 공간만 즉시 다시 탐색")
        self.act_repace.triggered.connect(self._replace_boxes_only)
        tb.addAction(self.act_repace)

        self.act_add_box = QAction("➕ 글상자 추가", self)
        self.act_add_box.setCheckable(True)
        self.act_add_box.setToolTip("켜고 도면 빈 곳을 클릭하면 글상자 1개 추가 후 자동 해제 (Shift+클릭으로 연속 추가, ESC로 취소)")
        self.act_add_box.toggled.connect(self.canvas.set_add_box_mode)
        tb.addAction(self.act_add_box)

        tb.addSeparator()

        self.act_save_pdf = QAction("💾 PDF 저장 (글상자 주석)", self)
        self.act_save_pdf.setShortcut(QKeySequence.StandardKey.Save)
        self.act_save_pdf.setToolTip("PDF 뷰어에서 편집/이동 가능한 글상자 주석 PDF로 저장 (Ctrl+S)")
        self.act_save_pdf.triggered.connect(lambda: self._export_pdf(editable=True))
        tb.addAction(self.act_save_pdf)

        self.act_save_flat_pdf = QAction("🖨 인쇄용 PDF", self)
        self.act_save_flat_pdf.setToolTip("글상자를 도면에 직접 병합(Flattened)한 PDF 저장")
        self.act_save_flat_pdf.triggered.connect(lambda: self._export_pdf(editable=False))
        tb.addAction(self.act_save_flat_pdf)

        self.act_save_img = QAction("🖼 TIF/PNG 저장", self)
        self.act_save_img.setToolTip("글상자가 그려진 TIF(멀티페이지) 또는 PNG 이미지로 저장")
        self.act_save_img.triggered.connect(self._export_image)
        tb.addAction(self.act_save_img)

        tb.addSeparator()

        self.act_save_proj = QAction("📋 작업 저장", self)
        self.act_save_proj.setToolTip("현재 글상자 배치 상태를 JSON 프로젝트 파일로 저장")
        self.act_save_proj.triggered.connect(self._save_project)
        tb.addAction(self.act_save_proj)

        self.act_load_proj = QAction("📥 작업 불러오기", self)
        self.act_load_proj.setToolTip("저장된 JSON 프로젝트 불러오기")
        self.act_load_proj.triggered.connect(self._load_project)
        tb.addAction(self.act_load_proj)

        tb.addSeparator()

        act_zoom_in = QAction("🔍+", self)
        act_zoom_in.setToolTip("확대")
        act_zoom_in.triggered.connect(self.canvas.zoom_in)
        tb.addAction(act_zoom_in)

        act_zoom_out = QAction("🔍-", self)
        act_zoom_out.setToolTip("축소")
        act_zoom_out.triggered.connect(self.canvas.zoom_out)
        tb.addAction(act_zoom_out)

        act_fit = QAction("⛶ 화면 맞춤", self)
        act_fit.setShortcut(QKeySequence("Ctrl+Z"))
        act_fit.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        act_fit.setToolTip("도면 전체 보기 (Ctrl+Z)")
        act_fit.triggered.connect(self.canvas.fit_to_view)
        tb.addAction(act_fit)

        tb.addSeparator()

        self.act_toggle_dims = QAction("치수 표시", self)
        self.act_toggle_dims.setCheckable(True)
        self.act_toggle_dims.setChecked(True)
        self.act_toggle_dims.toggled.connect(self.canvas.set_show_dimensions)
        tb.addAction(self.act_toggle_dims)

        self.act_toggle_leaders = QAction("지시선", self)
        self.act_toggle_leaders.setCheckable(True)
        self.act_toggle_leaders.setChecked(True)
        self.act_toggle_leaders.toggled.connect(self.canvas.set_show_leaders)
        tb.addAction(self.act_toggle_leaders)

        self.act_toggle_mask = QAction("형상 마스크", self)
        self.act_toggle_mask.setCheckable(True)
        self.act_toggle_mask.setChecked(False)
        self.act_toggle_mask.setToolTip("프로그램이 인식한 도면 형상(피해야 할 영역)을 반투명하게 표시")
        self.act_toggle_mask.toggled.connect(self.canvas.set_show_mask)
        tb.addAction(self.act_toggle_mask)

    def _build_list_tab(self) -> QWidget:
        widget = QWidget(self)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        self.lbl_summary = QLabel("인식된 치수: 0개  |  글상자: 0개")
        self.lbl_summary.setStyleSheet(
            "font-weight: bold; padding: 6px 8px; background: #f1f5f9; border-radius: 4px; color: #1e293b;"
        )
        layout.addWidget(self.lbl_summary)

        self.table = QTableWidget(0, 5, self)
        self.table.setHorizontalHeaderLabels(["표시", "#", "구분", "인식 값", "글상자 내용 (측정기)"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.CurrentChanged
            | QAbstractItemView.EditTrigger.SelectedClicked
            | QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
            | QAbstractItemView.EditTrigger.AnyKeyPressed
        )
        self.table.setItemDelegateForColumn(
            4,
            InstrumentComboDelegate(
                get_instruments=self._get_instruments,
                on_custom_instrument=None,
                parent=self.table,
            ),
        )
        self.table.verticalHeader().setVisible(False)
        self.table.cellClicked.connect(self._on_table_cell_clicked)
        self.table.itemChanged.connect(self._on_table_item_changed)
        layout.addWidget(self.table, 1)

        btn_row1 = QHBoxLayout()
        btn_reopt_one = QPushButton("선택 글상자 빈 공간 재탐색")
        btn_reopt_one.clicked.connect(self._reoptimize_selected_box)
        btn_del = QPushButton("선택 삭제")
        btn_del.clicked.connect(self._delete_selected_table_box)
        btn_row1.addWidget(btn_reopt_one)
        btn_row1.addWidget(btn_del)
        layout.addLayout(btn_row1)

        btn_row2 = QHBoxLayout()
        btn_all_on = QPushButton("모두 표시")
        btn_all_on.clicked.connect(lambda: self._set_all_boxes_visible(True))
        btn_all_off = QPushButton("모두 숨김")
        btn_all_off.clicked.connect(lambda: self._set_all_boxes_visible(False))
        btn_clear = QPushButton("전체 지우기")
        btn_clear.clicked.connect(self._clear_current_page_boxes)
        btn_row2.addWidget(btn_all_on)
        btn_row2.addWidget(btn_all_off)
        btn_row2.addWidget(btn_clear)
        layout.addLayout(btn_row2)

        hint = QLabel(
            "팁: 도면 글자·글상자 위에서 우클릭하면 바로 글상자 추가/삭제/측정기 입력이 가능합니다.\n"
            "'글상자 내용 (측정기)' 칸에서 앞글자(V, M, 2, 3, R, 탭, 각, 줄, 육)를 치면 자동완성됩니다."
        )
        hint.setStyleSheet("color: #64748b; font-size: 11px;")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        return widget

    def _build_settings_tab(self) -> QWidget:
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        # --- Group 1: Detection settings ---
        grp_det = QGroupBox("1. 치수 숫자 인식 설정")
        form_det = QFormLayout(grp_det)

        self.cmb_det_mode = QComboBox()
        self.cmb_det_mode.addItem("자동 (PDF 벡터텍스트 + OCR)", "auto")
        self.cmb_det_mode.addItem("OCR 전용 (스캔 도면 권장)", "ocr_only")
        self.cmb_det_mode.addItem("PDF 텍스트 전용 (초고속)", "pdf_text_only")
        form_det.addRow("인식 방식:", self.cmb_det_mode)

        self.cmb_device = QComboBox()
        self.cmb_device.addItem("자동 (외장 GPU 우선 / 없으면 CPU)", "auto")
        self.cmb_device.addItem("GPU 강제 사용", "gpu")
        self.cmb_device.addItem("CPU 전용", "cpu")
        self.cmb_device.currentIndexChanged.connect(self._on_device_pref_changed)
        form_det.addRow("연산 장치:", self.cmb_device)

        self.chk_vertical = QCheckBox("세로(90° 회전) 치수 숫자도 인식")
        self.chk_vertical.setChecked(self.det_settings.detect_vertical)
        form_det.addRow("", self.chk_vertical)

        self.chk_gdt = QCheckBox("기하공차 프레임 자동 인식 (진직도·위치도·직각도 등)")
        self.chk_gdt.setChecked(self.det_settings.detect_gdt)
        form_det.addRow("", self.chk_gdt)

        self.chk_symbols = QCheckBox("탭(M/PT)·탭깊이(DP)·R·C·기호(Ø, ±, °) 포함")
        self.chk_symbols.setChecked(self.det_settings.include_symbols)
        form_det.addRow("", self.chk_symbols)

        self.chk_split_tap_depth = QCheckBox("탭과 탭 깊이(예: M6 DP12) 각각 글상자 분리 생성")
        self.chk_split_tap_depth.setChecked(self.det_settings.split_tap_depth)
        form_det.addRow("", self.chk_split_tap_depth)

        self.chk_title_block = QCheckBox("우측 하단 표제란 영역 자동 제외")
        self.chk_title_block.setChecked(self.det_settings.exclude_title_block)
        form_det.addRow("", self.chk_title_block)

        self.chk_border_frame = QCheckBox("도면 외곽 윤곽선(구역번호)·도번 자동 제외")
        self.chk_border_frame.setChecked(self.det_settings.exclude_border_frame)
        form_det.addRow("", self.chk_border_frame)

        self.chk_notes_stamps = QCheckBox("주기란·수정내용 표·원형 도장 자동 제외")
        self.chk_notes_stamps.setChecked(self.det_settings.exclude_notes_and_stamps)
        form_det.addRow("", self.chk_notes_stamps)

        self.spn_min_conf = QDoubleSpinBox()
        self.spn_min_conf.setRange(0.1, 0.99)
        self.spn_min_conf.setSingleStep(0.05)
        self.spn_min_conf.setValue(self.det_settings.min_confidence)
        form_det.addRow("최소 OCR 신뢰도:", self.spn_min_conf)

        self.cmb_pdf_dpi = QComboBox()
        for dpi in (150, 200, 240, 280, 300):
            self.cmb_pdf_dpi.addItem(f"{dpi} DPI", dpi)
        self.cmb_pdf_dpi.setCurrentIndex(2)  # 240 DPI
        form_det.addRow("PDF 해상도:", self.cmb_pdf_dpi)

        layout.addWidget(grp_det)

        # --- Group 2: Empty-space placement settings ---
        grp_place = QGroupBox("2. 빈 공간 탐색 및 글상자 배치 설정")
        form_place = QFormLayout(grp_place)

        self.chk_auto_size = QCheckBox("치수 글자 크기에 맞춰 글상자 크기 자동 조정")
        self.chk_auto_size.setChecked(self.place_settings.auto_box_size)
        self.chk_auto_size.toggled.connect(self._on_auto_size_toggled)
        form_place.addRow("", self.chk_auto_size)

        size_row = QHBoxLayout()
        self.spn_box_w = QSpinBox()
        self.spn_box_w.setRange(30, 500)
        self.spn_box_w.setValue(self.place_settings.box_width_px)
        self.spn_box_w.setSuffix(" px")
        self.spn_box_h = QSpinBox()
        self.spn_box_h.setRange(18, 200)
        self.spn_box_h.setValue(self.place_settings.box_height_px)
        self.spn_box_h.setSuffix(" px")
        self.spn_box_w.setEnabled(not self.place_settings.auto_box_size)
        self.spn_box_h.setEnabled(not self.place_settings.auto_box_size)
        size_row.addWidget(QLabel("가로:"))
        size_row.addWidget(self.spn_box_w)
        size_row.addWidget(QLabel("세로:"))
        size_row.addWidget(self.spn_box_h)
        form_place.addRow("수동 글상자 크기:", size_row)

        self.cmb_label_tpl = QComboBox()
        self.cmb_label_tpl.addItem("빈 글상자 (실측값 기입용)", "empty")
        self.cmb_label_tpl.addItem("순번 표시 (1, 2, 3...)", "index")
        self.cmb_label_tpl.addItem("인식된 치수값 표시 (예: 25.5)", "dimension")
        self.cmb_label_tpl.addItem("순번 + 치수값 (예: #1 25.5)", "index_dim")
        self.cmb_label_tpl.addItem("사용자 지정 텍스트", "custom")
        form_place.addRow("기본 글상자 내용:", self.cmb_label_tpl)

        self.edt_custom_prefix = QLineEdit()
        self.edt_custom_prefix.setPlaceholderText("예: 실측:  또는  No.")
        form_place.addRow("접두사/고정 문구:", self.edt_custom_prefix)

        self.cmb_pref_dir = QComboBox()
        self.cmb_pref_dir.addItem("자동 (가장 가까운 빈 공간)", "any")
        self.cmb_pref_dir.addItem("위쪽 우선", "top")
        self.cmb_pref_dir.addItem("오른쪽 우선", "right")
        self.cmb_pref_dir.addItem("아래쪽 우선", "bottom")
        self.cmb_pref_dir.addItem("왼쪽 우선", "left")
        form_place.addRow("선호 배치 방향:", self.cmb_pref_dir)

        self.spn_clearance = QSpinBox()
        self.spn_clearance.setRange(0, 30)
        self.spn_clearance.setValue(self.place_settings.ink_clearance_px)
        self.spn_clearance.setSuffix(" px")
        form_place.addRow("도면 형상 안전 여백:", self.spn_clearance)

        self.spn_max_radius = QSpinBox()
        self.spn_max_radius.setRange(60, 1200)
        self.spn_max_radius.setSingleStep(20)
        self.spn_max_radius.setValue(self.place_settings.max_search_radius_px)
        self.spn_max_radius.setSuffix(" px")
        form_place.addRow("최대 탐색 반경:", self.spn_max_radius)

        self.spn_ink_thresh = QSpinBox()
        self.spn_ink_thresh.setRange(120, 250)
        self.spn_ink_thresh.setValue(self.place_settings.ink_threshold)
        self.spn_ink_thresh.setToolTip("값이 높을수록 아주 흐린 도면 선도 형상으로 인식하여 회피합니다 (기본 228)")
        form_place.addRow("도면 선 검출 감도:", self.spn_ink_thresh)

        layout.addWidget(grp_place)

        # --- Group 3: Visual style ---
        grp_style = QGroupBox("3. 글상자 스타일")
        form_style = QFormLayout(grp_style)

        self.chk_leader = QCheckBox("치수와 글상자를 지시선으로 연결")
        self.chk_leader.setChecked(self.place_settings.show_leader_line)
        self.chk_leader.toggled.connect(self._on_style_live_changed)
        form_style.addRow("", self.chk_leader)

        color_row = QHBoxLayout()
        self.btn_border_color = QPushButton("테두리 색상")
        self.btn_border_color.clicked.connect(self._pick_border_color)
        self.lbl_border_swatch = QLabel("   ")
        self._update_color_swatch()
        color_row.addWidget(self.btn_border_color)
        color_row.addWidget(self.lbl_border_swatch)
        color_row.addStretch()
        form_style.addRow("글상자 테두리:", color_row)

        self.spn_border_w = QDoubleSpinBox()
        self.spn_border_w.setRange(0.5, 6.0)
        self.spn_border_w.setSingleStep(0.5)
        self.spn_border_w.setValue(self.place_settings.border_width_px)
        self.spn_border_w.valueChanged.connect(self._on_style_live_changed)
        form_style.addRow("테두리 두께:", self.spn_border_w)

        self.chk_match_font = QCheckBox("도면 대표 치수 크기로 글자 크기 자동 통일")
        self.chk_match_font.setChecked(self.place_settings.match_drawing_font_size)
        self.chk_match_font.toggled.connect(self._on_match_font_toggled)
        form_style.addRow("", self.chk_match_font)

        self.lbl_auto_font_info = QLabel("자동 크기: 도면 분석 후 자동 계산됨")
        self.lbl_auto_font_info.setStyleSheet("color: #0369a1; font-size: 11px;")
        form_style.addRow("", self.lbl_auto_font_info)

        self.spn_font_pt = QDoubleSpinBox()
        self.spn_font_pt.setRange(6.0, 48.0)
        self.spn_font_pt.setSingleStep(1.0)
        self.spn_font_pt.setValue(self.place_settings.font_size_pt)
        self.spn_font_pt.setSuffix(" pt")
        self.spn_font_pt.setEnabled(not self.place_settings.match_drawing_font_size)
        self.spn_font_pt.valueChanged.connect(self._on_style_live_changed)
        form_style.addRow("수동 글자 크기:", self.spn_font_pt)

        self.sld_opacity = QSlider(Qt.Orientation.Horizontal)
        self.sld_opacity.setRange(0, 100)
        self.sld_opacity.setValue(int(self.place_settings.fill_opacity * 100))
        self.sld_opacity.valueChanged.connect(self._on_style_live_changed)
        form_style.addRow("배경 불투명도:", self.sld_opacity)

        layout.addWidget(grp_style)

        # --- Group 4: Measurement instrument dropdown list ---
        grp_inst = QGroupBox("4. 측정기 드롭다운 / 자동완성 목록 (한 줄에 하나씩)")
        inst_layout = QVBoxLayout(grp_inst)
        self.txt_instruments = QPlainTextEdit()
        self.txt_instruments.setMaximumHeight(130)
        self.txt_instruments.setPlainText("\n".join(self.instruments))
        inst_layout.addWidget(self.txt_instruments)

        btn_save_inst = QPushButton("측정기 목록 적용 및 저장")
        btn_save_inst.clicked.connect(self._apply_instruments_from_editor)
        inst_layout.addWidget(btn_save_inst)
        layout.addWidget(grp_inst)

        btn_apply_replace = QPushButton("🔄 이 설정으로 글상자 즉시 재배치")
        btn_apply_replace.setMinimumHeight(36)
        btn_apply_replace.setStyleSheet(
            "QPushButton { background-color: #2563eb; color: white; font-weight: bold; border-radius: 5px; }"
            "QPushButton:hover { background-color: #1d4ed8; }"
        )
        btn_apply_replace.clicked.connect(self._replace_boxes_only)
        layout.addWidget(btn_apply_replace)

        layout.addStretch(1)
        scroll.setWidget(content)
        return scroll

    def _apply_stylesheet(self) -> None:
        font = QFont("Malgun Gothic", 9)
        self.setFont(font)
        self.setStyleSheet(
            """
            QToolBar {
                background: #f8fafc;
                border-bottom: 1px solid #cbd5e1;
                spacing: 4px;
                padding: 4px;
            }
            QToolButton {
                padding: 5px 8px;
                border-radius: 4px;
                color: #0f172a;
            }
            QToolButton:hover {
                background: #e2e8f0;
            }
            QToolButton:checked {
                background: #dbeafe;
                border: 1px solid #3b82f6;
            }
            QGroupBox {
                font-weight: bold;
                border: 1px solid #cbd5e1;
                border-radius: 6px;
                margin-top: 8px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 4px;
                color: #1e293b;
            }
            """
        )

    # ------------------------------------------------------------------ Settings sync
    def _sync_settings_from_ui(self) -> Tuple[DetectionSettings, PlacementSettings]:
        self.det_settings.mode = str(self.cmb_det_mode.currentData())
        self.det_settings.device = str(self.cmb_device.currentData())
        self.det_settings.detect_vertical = self.chk_vertical.isChecked()
        self.det_settings.detect_gdt = self.chk_gdt.isChecked()
        self.det_settings.include_symbols = self.chk_symbols.isChecked()
        self.det_settings.split_tap_depth = self.chk_split_tap_depth.isChecked()
        self.det_settings.exclude_title_block = self.chk_title_block.isChecked()
        self.det_settings.exclude_border_frame = self.chk_border_frame.isChecked()
        self.det_settings.exclude_notes_and_stamps = self.chk_notes_stamps.isChecked()
        self.det_settings.min_confidence = float(self.spn_min_conf.value())
        self.det_settings.pdf_render_dpi = int(self.cmb_pdf_dpi.currentData())

        self.place_settings.auto_box_size = self.chk_auto_size.isChecked()
        self.place_settings.box_width_px = int(self.spn_box_w.value())
        self.place_settings.box_height_px = int(self.spn_box_h.value())
        self.place_settings.label_template = str(self.cmb_label_tpl.currentData())
        self.place_settings.custom_prefix = self.edt_custom_prefix.text()
        self.place_settings.preferred_direction = str(self.cmb_pref_dir.currentData())
        self.place_settings.ink_clearance_px = int(self.spn_clearance.value())
        self.place_settings.max_search_radius_px = int(self.spn_max_radius.value())
        self.place_settings.ink_threshold = int(self.spn_ink_thresh.value())
        self.place_settings.show_leader_line = self.chk_leader.isChecked()
        self.place_settings.border_width_px = float(self.spn_border_w.value())
        self.place_settings.match_drawing_font_size = self.chk_match_font.isChecked()
        self.place_settings.effective_char_px = float(
            self.pages_char_px.get(self.current_page_idx, 0.0)
        )
        self.place_settings.font_size_pt = float(self.spn_font_pt.value())
        self.place_settings.fill_opacity = self.sld_opacity.value() / 100.0

        return replace(self.det_settings), replace(self.place_settings)

    def _on_auto_size_toggled(self, checked: bool) -> None:
        self.spn_box_w.setEnabled(not checked)
        self.spn_box_h.setEnabled(not checked)

    def _on_match_font_toggled(self, checked: bool) -> None:
        self.spn_font_pt.setEnabled(not checked)
        self._on_style_live_changed()

    def _update_auto_font_label(self) -> None:
        rep_px = self.pages_char_px.get(self.current_page_idx, 0.0)
        if rep_px > 0.0 and self.doc is not None:
            loaded = self.doc.get_page(self.current_page_idx)
            img_h = max(1, loaded.image_bgr.shape[0])
            sy = loaded.pdf_height_pt / float(img_h) if loaded.pdf_height_pt > 0 else 72.0 / loaded.dpi_y
            est_pt = rep_px * sy * 1.24
            self.lbl_auto_font_info.setText(
                f"감지된 도면 대표 치수 크기: 약 {rep_px:.1f} px (PDF {est_pt:.1f} pt)"
            )
        else:
            self.lbl_auto_font_info.setText("자동 크기: 도면 분석 후 자동 계산됨")

    def _on_device_pref_changed(self) -> None:
        pref = str(self.cmb_device.currentData())
        dev_info = resolve_compute_device(pref)
        self.lbl_device.setText(f"  연산장치: {dev_info.summary}  ")
        self.lbl_device.setStyleSheet(
            "color: #0f766e; font-weight: bold;" if dev_info.use_gpu else "color: #475569;"
        )

    def _update_color_swatch(self) -> None:
        r, g, b = self.place_settings.border_color
        self.lbl_border_swatch.setStyleSheet(
            f"background-color: rgb({r},{g},{b}); border: 1px solid #334155; min-width: 28px; border-radius: 3px;"
        )

    def _pick_border_color(self) -> None:
        r, g, b = self.place_settings.border_color
        col = QColorDialog.getColor(QColor(r, g, b), self, "글상자 테두리 색상 선택")
        if col.isValid():
            self.place_settings.border_color = (col.red(), col.green(), col.blue())
            self._update_color_swatch()
            self._on_style_live_changed()

    def _on_style_live_changed(self) -> None:
        _, place_s = self._sync_settings_from_ui()
        self.canvas.refresh_all_styles(place_s)

    # ------------------------------------------------------------------ File & Page ops
    def _prompt_open_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "도면 파일 열기 (TIF / PDF)",
            "",
            "도면 파일 (*.tif *.tiff *.pdf);;TIFF 이미지 (*.tif *.tiff);;PDF 문서 (*.pdf);;모든 파일 (*.*)",
        )
        if path:
            self.open_file(path)

    def open_file(self, file_path: str, auto_analyze: bool = True) -> None:
        if self._is_busy():
            QMessageBox.information(self, "작업 중", "현재 진행 중인 분석이 끝난 후 파일을 열어주세요.")
            return

        det_s, _ = self._sync_settings_from_ui()
        try:
            new_doc = DrawingDocument(file_path, pdf_dpi=det_s.pdf_render_dpi)
        except Exception as exc:
            QMessageBox.critical(self, "파일 열기 실패", str(exc))
            return

        if self.doc is not None:
            self.doc.close()

        self.doc = new_doc
        self.current_page_idx = 0
        self.pages_dims.clear()
        self.pages_boxes.clear()
        self.pages_analyzers.clear()
        self.pages_char_px.clear()

        self.setWindowTitle(f"OCRmeas — {os.path.basename(file_path)}")
        self._load_current_page_to_view(fit=True)
        if auto_analyze:
            self.lbl_status.setText(
                f"열림: {os.path.basename(file_path)} ({self.doc.page_count}페이지) — 자동 인식 & 글상자 생성 시작..."
            )
            QTimer.singleShot(0, self._run_analysis_current_page)
        else:
            self.lbl_status.setText(
                f"열림: {os.path.basename(file_path)} ({self.doc.page_count}페이지)"
            )

    def _load_current_page_to_view(self, fit: bool = True) -> None:
        if self.doc is None:
            return
        loaded = self.doc.get_page(self.current_page_idx)
        self.canvas.set_image(loaded.image_bgr, fit=fit)

        dims = self.pages_dims.get(self.current_page_idx, [])
        boxes = self.pages_boxes.get(self.current_page_idx, [])
        analyzer = self.pages_analyzers.get(self.current_page_idx)
        self.place_settings.effective_char_px = float(
            self.pages_char_px.get(self.current_page_idx, 0.0)
        )
        self._update_auto_font_label()

        self.canvas.set_occupancy_mask(analyzer)
        self.canvas.set_overlays(dims, boxes, self.place_settings)
        self._refresh_table()

        h, w = loaded.image_bgr.shape[:2]
        self.lbl_page_info.setText(
            f"{os.path.basename(self.doc.file_path)}  |  페이지 {self.current_page_idx + 1} / {self.doc.page_count}  "
            f"({w} × {h} px, {loaded.dpi_x:.0f} DPI)"
        )
        self.btn_prev_page.setEnabled(self.current_page_idx > 0)
        self.btn_next_page.setEnabled(self.current_page_idx < self.doc.page_count - 1)

    def _prev_page(self) -> None:
        if self.doc and self.current_page_idx > 0:
            self.current_page_idx -= 1
            self._load_current_page_to_view(fit=True)

    def _next_page(self) -> None:
        if self.doc and self.current_page_idx < self.doc.page_count - 1:
            self.current_page_idx += 1
            self._load_current_page_to_view(fit=True)

    # ------------------------------------------------------------------ Analysis & Placement
    def _is_busy(self) -> bool:
        return (
            (self._worker is not None and self._worker.isRunning())
            or (self._batch_worker is not None and self._batch_worker.isRunning())
            or (getattr(self, "_replace_worker", None) is not None and self._replace_worker.isRunning())
        )

    def _set_busy_ui(self, busy: bool) -> None:
        self.progress_bar.setVisible(busy)
        self.btn_cancel.setVisible(busy)
        for act in (
            self.act_open,
            self.act_batch,
            self.act_analyze,
            self.act_analyze_all,
            self.act_repace,
            self.act_save_pdf,
            self.act_save_flat_pdf,
            self.act_save_img,
        ):
            act.setEnabled(not busy)

    def _cancel_running_task(self) -> None:
        if self._worker and self._worker.isRunning():
            self._worker.cancel()
        if self._batch_worker and self._batch_worker.isRunning():
            self._batch_worker.cancel()
        self.lbl_status.setText("취소 요청 중...")

    def _run_analysis_current_page(self) -> None:
        if self.doc is None:
            self._prompt_open_file()
            return
        self._start_analysis([self.current_page_idx])

    def _run_analysis_all_pages(self) -> None:
        if self.doc is None:
            self._prompt_open_file()
            return
        self._start_analysis(list(range(self.doc.page_count)))

    def _start_analysis(self, page_indices: List[int]) -> None:
        if self.doc is None or self._is_busy():
            return

        det_s, place_s = self._sync_settings_from_ui()
        # Reload PDF if DPI changed
        if self.doc.source_type == "pdf" and self.doc.pdf_dpi != det_s.pdf_render_dpi:
            fpath = self.doc.file_path
            self.doc.close()
            self.doc = DrawingDocument(fpath, pdf_dpi=det_s.pdf_render_dpi)
            self._load_current_page_to_view(fit=True)

        self._set_busy_ui(True)
        self.progress_bar.setValue(0)
        self.lbl_status.setText("치수 인식 및 빈 공간 탐색 시작...")

        self._worker = AnalysisWorker(self.doc, page_indices, det_s, place_s, self)
        self._worker.progress.connect(self._on_worker_progress)
        self._worker.page_done.connect(self._on_worker_page_done)
        self._worker.finished_all.connect(self._on_worker_finished)
        self._worker.start()

    def _on_worker_progress(self, pct: int, msg: str) -> None:
        self.progress_bar.setValue(pct)
        self.lbl_status.setText(msg)

    def _on_worker_page_done(
        self,
        page_idx: int,
        dims: List[DimensionItem],
        boxes: List[TextBoxItem],
        analyzer: EmptySpaceAnalyzer,
    ) -> None:
        self.pages_dims[page_idx] = dims
        self.pages_boxes[page_idx] = boxes
        self.pages_analyzers[page_idx] = analyzer
        self.pages_char_px[page_idx] = float(analyzer.rep_char_px)
        if page_idx == self.current_page_idx:
            self.place_settings.effective_char_px = float(analyzer.rep_char_px)
            self._update_auto_font_label()
            self.canvas.set_occupancy_mask(analyzer)
            self.canvas.set_overlays(dims, boxes, self.place_settings)
            self._refresh_table()

    def _on_worker_finished(self, ok: bool, msg: str) -> None:
        self._set_busy_ui(False)
        self.lbl_status.setText(msg)
        if not ok:
            QMessageBox.warning(self, "분석 알림", msg)

    def _on_canvas_add_mode_changed(self, enabled: bool) -> None:
        if self.act_add_box.isChecked() != enabled:
            self.act_add_box.blockSignals(True)
            self.act_add_box.setChecked(enabled)
            self.act_add_box.blockSignals(False)

    def _replace_boxes_only(self) -> None:
        """Re-run empty-space placement quickly in a background thread without freezing the UI."""
        if self.doc is None or self._is_busy():
            return
        # Always exit add-box mode so user can immediately move/resize boxes afterward
        self.canvas.set_add_box_mode(False)

        dims = self.pages_dims.get(self.current_page_idx, [])
        if not dims:
            QMessageBox.information(
                self,
                "인식된 치수 없음",
                "먼저 '자동 인식 & 글상자 생성 (F5)'을 실행하여 치수를 인식해주세요.",
            )
            return

        _, place_s = self._sync_settings_from_ui()
        p_idx = self.current_page_idx
        loaded = self.doc.get_page(p_idx)

        # Preserve manual boxes and any instrument labels the user already typed
        prev_boxes = self.pages_boxes.get(p_idx, [])
        manual_boxes = [b for b in prev_boxes if b.manual]
        prev_text_by_dim = {
            b.dimension_id: b.text
            for b in prev_boxes
            if not b.manual and b.dimension_id is not None and b.text
        }

        # Reuse cached analyzer if ink threshold & clearance haven't changed (saves full image rebuild!)
        cached_analyzer = self.pages_analyzers.get(p_idx)
        can_reuse = (
            cached_analyzer is not None
            and cached_analyzer.settings.ink_threshold == place_s.ink_threshold
            and cached_analyzer.settings.ink_clearance_px == place_s.ink_clearance_px
            and len(cached_analyzer.dimensions) == len(dims)
        )

        self._set_busy_ui(True)
        self.progress_bar.setValue(10)
        self.lbl_status.setText("글상자 빈 공간 재배치 중...")

        class _ReplaceWorker(QThread):
            done = pyqtSignal(int, list, object)
            failed = pyqtSignal(str)

            def run(self_w) -> None:
                try:
                    if can_reuse and cached_analyzer is not None:
                        analyzer = cached_analyzer
                        analyzer.settings = place_s
                    else:
                        analyzer = EmptySpaceAnalyzer(loaded.image_bgr, dims, place_s)

                    boxes = analyzer.place_all(existing_boxes=manual_boxes)
                    # Keep user-entered instrument labels if label_template is empty
                    if place_s.label_template == "empty" and prev_text_by_dim:
                        for b in boxes:
                            if b.dimension_id in prev_text_by_dim:
                                b.text = prev_text_by_dim[b.dimension_id]

                    if manual_boxes:
                        next_id = max([b.id for b in boxes], default=0) + 1
                        for mb in manual_boxes:
                            mb.id = next_id
                            next_id += 1
                            boxes.append(mb)

                    self_w.done.emit(p_idx, boxes, analyzer)
                except Exception as exc:
                    self_w.failed.emit(str(exc))

        rw = _ReplaceWorker(self)
        self._replace_worker = rw

        def _on_done(page_i: int, new_boxes: list, new_analyzer: EmptySpaceAnalyzer) -> None:
            self._set_busy_ui(False)
            self.pages_analyzers[page_i] = new_analyzer
            self.pages_boxes[page_i] = new_boxes
            self.pages_char_px[page_i] = float(new_analyzer.rep_char_px)
            if page_i == self.current_page_idx:
                place_s.effective_char_px = float(new_analyzer.rep_char_px)
                self.place_settings.effective_char_px = float(new_analyzer.rep_char_px)
                self._update_auto_font_label()
                self.canvas.set_occupancy_mask(new_analyzer)
                self.canvas.set_overlays(dims, new_boxes, place_s)
                self._refresh_table()
            clean_cnt = sum(1 for b in new_boxes if not b.overlapping)
            self.lbl_status.setText(
                f"글상자 재배치 완료: 총 {len(new_boxes)}개 중 {clean_cnt}개가 도면 형상과 겹치지 않게 배치되었습니다."
            )

        def _on_failed(err: str) -> None:
            self._set_busy_ui(False)
            QMessageBox.warning(self, "재배치 오류", f"글상자 재배치 중 오류가 발생했습니다:\n{err}")

        rw.done.connect(_on_done)
        rw.failed.connect(_on_failed)
        rw.start()

    # ------------------------------------------------------------------ Table & Canvas Sync
    def _refresh_table(self) -> None:
        self._updating_table = True
        try:
            dims = self.pages_dims.get(self.current_page_idx, [])
            boxes = self.pages_boxes.get(self.current_page_idx, [])
            dim_map = {d.id: d for d in dims}

            self.table.setRowCount(len(boxes))
            clean_count = 0
            overlap_count = 0

            for row, tb in enumerate(boxes):
                if tb.visible:
                    if tb.overlapping:
                        overlap_count += 1
                    else:
                        clean_count += 1

                # Col 0: Visible checkbox
                chk_item = QTableWidgetItem()
                chk_item.setFlags(
                    Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                )
                chk_item.setCheckState(
                    Qt.CheckState.Checked if tb.visible else Qt.CheckState.Unchecked
                )
                chk_item.setData(Qt.ItemDataRole.UserRole, tb.id)
                self.table.setItem(row, 0, chk_item)

                # Col 1: ID
                id_item = QTableWidgetItem(str(tb.id))
                id_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                id_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(row, 1, id_item)

                # Col 2: Category badge
                cat_txt = dim_map[tb.dimension_id].category if tb.dimension_id in dim_map else "수동"
                cat_item = QTableWidgetItem(cat_txt)
                cat_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                cat_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                cat_color_map = {
                    "치수": QColor(37, 99, 235),
                    "탭": QColor(147, 51, 234),
                    "탭깊이": QColor(192, 38, 211),
                    "R값": QColor(13, 148, 136),
                    "C값": QColor(2, 132, 199),
                    "기하공차": QColor(217, 119, 6),
                }
                if cat_txt in cat_color_map:
                    cat_item.setForeground(cat_color_map[cat_txt])
                self.table.setItem(row, 2, cat_item)

                # Col 3: Detected dimension text
                dim_txt = dim_map[tb.dimension_id].text if tb.dimension_id in dim_map else "(수동)"
                dim_item = QTableWidgetItem(dim_txt)
                dim_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                self.table.setItem(row, 3, dim_item)

                # Col 4: Editable instrument dropdown / autocomplete content
                txt_item = QTableWidgetItem(tb.text)
                txt_item.setFlags(
                    Qt.ItemFlag.ItemIsEditable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                )
                self.table.setItem(row, 4, txt_item)

            self._refresh_summary_only()
        finally:
            self._updating_table = False

    def _on_table_cell_clicked(self, row: int, col: int) -> None:
        item0 = self.table.item(row, 0)
        if item0 is None:
            return
        box_id = int(item0.data(Qt.ItemDataRole.UserRole))
        self.canvas.focus_on_box(box_id)

    def _on_table_item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating_table:
            return
        row = item.row()
        item0 = self.table.item(row, 0)
        if item0 is None:
            return
        box_id = int(item0.data(Qt.ItemDataRole.UserRole))
        boxes = self.pages_boxes.get(self.current_page_idx, [])
        tb = next((b for b in boxes if b.id == box_id), None)
        if tb is None:
            return

        if item.column() == 0:
            tb.visible = item.checkState() == Qt.CheckState.Checked
            self.canvas.update_box_item(tb)
            self._refresh_summary_only()
        elif item.column() == 4:
            tb.text = item.text()
            self.canvas.update_box_item(tb)

    def _refresh_summary_only(self) -> None:
        dims = self.pages_dims.get(self.current_page_idx, [])
        boxes = self.pages_boxes.get(self.current_page_idx, [])
        clean = sum(1 for b in boxes if b.visible and not b.overlapping)
        ov = sum(1 for b in boxes if b.visible and b.overlapping)
        tap_cnt = sum(1 for d in dims if d.category in ("탭", "탭깊이"))
        rc_cnt = sum(1 for d in dims if d.category in ("R값", "C값"))
        gdt_cnt = sum(1 for d in dims if d.category == "기하공차")
        self.lbl_summary.setText(
            f"총 {len(dims)}개 (탭/깊이 {tap_cnt} · R/C {rc_cnt} · 공차 {gdt_cnt})  |  깨끗함: {clean}  |  겹침주의: {ov}"
        )

    def _on_canvas_box_selected(self, box_id: int) -> None:
        for row in range(self.table.rowCount()):
            it0 = self.table.item(row, 0)
            if it0 and int(it0.data(Qt.ItemDataRole.UserRole)) == box_id:
                self.table.selectRow(row)
                self.table.scrollToItem(it0)
                break

    def _on_canvas_box_modified(self, box_id: int) -> None:
        boxes = self.pages_boxes.get(self.current_page_idx, [])
        tb = next((b for b in boxes if b.id == box_id), None)
        if tb is None:
            return
        self._updating_table = True
        try:
            for row in range(self.table.rowCount()):
                it0 = self.table.item(row, 0)
                if it0 and int(it0.data(Qt.ItemDataRole.UserRole)) == box_id:
                    txt_it = self.table.item(row, 4)
                    if txt_it:
                        txt_it.setText(tb.text)
                    break
            self._refresh_summary_only()
        finally:
            self._updating_table = False

    # ------------------------------------------------------------------ Instruments List Persistence
    @staticmethod
    def _instruments_config_path() -> str:
        if getattr(sys, "frozen", False):
            root_dir = os.path.dirname(os.path.abspath(sys.executable))
        else:
            root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(root_dir, "instruments.json")

    def _load_instruments_list(self) -> List[str]:
        path = self._instruments_config_path()
        if os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list) and all(isinstance(x, str) for x in data):
                    cleaned = [x.strip() for x in data if x.strip()]
                    if cleaned:
                        return cleaned
            except Exception:
                pass
        return list(DEFAULT_INSTRUMENTS)

    def _save_instruments_list(self) -> None:
        try:
            with open(self._instruments_config_path(), "w", encoding="utf-8") as f:
                json.dump(self.instruments, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def _get_instruments(self) -> List[str]:
        return list(self.instruments)

    def _register_custom_instrument(self, name: str) -> None:
        cleaned = name.strip()
        if not cleaned:
            return
        if not any(x.lower() == cleaned.lower() for x in self.instruments):
            self.instruments.append(cleaned)
            if hasattr(self, "txt_instruments"):
                self.txt_instruments.setPlainText("\n".join(self.instruments))
            self._save_instruments_list()

    def _apply_instruments_from_editor(self) -> None:
        lines = [ln.strip() for ln in self.txt_instruments.toPlainText().splitlines() if ln.strip()]
        if not lines:
            lines = list(DEFAULT_INSTRUMENTS)
            self.txt_instruments.setPlainText("\n".join(lines))
        self.instruments = lines
        self._save_instruments_list()
        self.lbl_status.setText(f"측정기 목록 {len(self.instruments)}개 저장 완료")

    def _on_delete_box_by_id(self, box_id: int) -> None:
        boxes = self.pages_boxes.get(self.current_page_idx, [])
        self.pages_boxes[self.current_page_idx] = [b for b in boxes if b.id != box_id]
        self.canvas.remove_single_box_overlay(box_id)
        self._refresh_table()

    def _delete_selected_table_box(self) -> None:
        row = self.table.currentRow()
        if row < 0:
            return
        it0 = self.table.item(row, 0)
        if it0:
            self._on_delete_box_by_id(int(it0.data(Qt.ItemDataRole.UserRole)))

    def _reoptimize_selected_box(self) -> None:
        row = self.table.currentRow()
        if row < 0:
            return
        it0 = self.table.item(row, 0)
        if not it0:
            return
        self._reoptimize_box_by_id(int(it0.data(Qt.ItemDataRole.UserRole)))

    def _reoptimize_box_by_id(self, box_id: int) -> None:
        if self.doc is None:
            return
        boxes = self.pages_boxes.get(self.current_page_idx, [])
        dims = self.pages_dims.get(self.current_page_idx, [])
        tb = next((b for b in boxes if b.id == box_id), None)
        if tb is None or tb.dimension_id is None:
            return
        dim = next((d for d in dims if d.id == tb.dimension_id), None)
        if dim is None:
            return

        _, place_s = self._sync_settings_from_ui()
        analyzer = self.pages_analyzers.get(self.current_page_idx)
        if analyzer is None:
            loaded = self.doc.get_page(self.current_page_idx)
            analyzer = EmptySpaceAnalyzer(loaded.image_bgr, dims, place_s)
            self.pages_analyzers[self.current_page_idx] = analyzer
        else:
            analyzer.settings = place_s

        other_bboxes = [b.bbox for b in boxes if b.id != box_id and b.visible]
        new_tb = analyzer.find_single_clean_spot(dim, other_bboxes)
        tb.bbox = new_tb.bbox
        tb.overlapping = new_tb.overlapping
        tb.overlap_ratio = new_tb.overlap_ratio
        tb.anchor_point = new_tb.anchor_point

        self.canvas.update_box_item(tb)
        self._on_canvas_box_modified(tb.id)
        self.canvas.focus_on_box(tb.id)

    def _on_dim_delete_box(self, dim_id: int) -> None:
        boxes = self.pages_boxes.get(self.current_page_idx, [])
        target_ids = [b.id for b in boxes if b.dimension_id == dim_id]
        if not target_ids:
            return
        self.pages_boxes[self.current_page_idx] = [b for b in boxes if b.dimension_id != dim_id]
        for bid in target_ids:
            self.canvas.remove_single_box_overlay(bid)
        self._refresh_table()
        self.lbl_status.setText(f"치수 #{dim_id}의 글상자를 삭제했습니다.")

    def _on_dim_add_box(self, dim_id: int) -> None:
        if self.doc is None:
            return
        dims = self.pages_dims.get(self.current_page_idx, [])
        dim = next((d for d in dims if d.id == dim_id), None)
        if dim is None:
            return

        _, place_s = self._sync_settings_from_ui()
        boxes = self.pages_boxes.setdefault(self.current_page_idx, [])

        # If a hidden box already exists for this dimension, simply make it visible
        existing = next((b for b in boxes if b.dimension_id == dim_id), None)
        if existing is not None:
            existing.visible = True
            self.canvas.update_box_item(existing)
            self._refresh_table()
            self.canvas.focus_on_box(existing.id)
            return

        analyzer = self.pages_analyzers.get(self.current_page_idx)
        if analyzer is None:
            loaded = self.doc.get_page(self.current_page_idx)
            analyzer = EmptySpaceAnalyzer(loaded.image_bgr, dims, place_s)
            self.pages_analyzers[self.current_page_idx] = analyzer
        else:
            analyzer.settings = place_s

        other_bboxes = [b.bbox for b in boxes if b.visible]
        new_tb = analyzer.find_single_clean_spot(dim, other_bboxes)
        used_ids = {b.id for b in boxes}
        if new_tb.id in used_ids:
            new_tb.id = max(used_ids, default=0) + 1
        boxes.append(new_tb)

        self.canvas.add_single_box_overlay(new_tb)
        self._refresh_table()
        self.canvas.focus_on_box(new_tb.id)
        self.lbl_status.setText(f"치수 #{dim.id} ({dim.text}) 근처 빈 공간에 글상자를 추가했습니다.")

    def _on_smart_box_at_point(self, x: float, y: float) -> None:
        """Right-click on any undetected text/dimension on the drawing ->
        anchor a leader at that text and auto-place a text box in the nearest clean empty space."""
        if self.doc is None:
            return
        _, place_s = self._sync_settings_from_ui()
        p_idx = self.current_page_idx
        loaded = self.doc.get_page(p_idx)
        img_h, img_w = loaded.image_bgr.shape[:2]

        dims = self.pages_dims.setdefault(p_idx, [])
        boxes = self.pages_boxes.setdefault(p_idx, [])
        next_id = max([b.id for b in boxes] + [d.id for d in dims], default=0) + 1

        # Create a compact anchor bbox around the right-clicked text position
        aw, ah = 46.0, 24.0
        dim_bbox = BBox(
            max(0.0, min(img_w - aw, x - aw / 2.0)),
            max(0.0, min(img_h - ah, y - ah / 2.0)),
            aw,
            ah,
        )
        new_dim = DimensionItem(
            id=next_id,
            text="(수동)",
            bbox=dim_bbox,
            confidence=1.0,
            source="manual",
            angle=0.0,
            category="치수",
        )
        dims.append(new_dim)

        analyzer = self.pages_analyzers.get(p_idx)
        if analyzer is None:
            analyzer = EmptySpaceAnalyzer(loaded.image_bgr, dims, place_s)
            self.pages_analyzers[p_idx] = analyzer
        else:
            analyzer.settings = place_s

        other_bboxes = [b.bbox for b in boxes if b.visible]
        new_tb = analyzer.find_single_clean_spot(new_dim, other_bboxes)
        new_tb.id = next_id
        new_tb.dimension_id = new_dim.id
        boxes.append(new_tb)

        self.canvas.set_overlays(dims, boxes, place_s)
        self._refresh_table()
        self.canvas.focus_on_box(new_tb.id)
        self.lbl_status.setText(
            f"선택한 글자 위치에 글상자 #{new_tb.id} 및 지시선을 추가했습니다."
        )

    def _on_manual_box_add(self, x: float, y: float, keep_mode: bool = False) -> None:
        if self.doc is None:
            return
        _, place_s = self._sync_settings_from_ui()
        boxes = self.pages_boxes.setdefault(self.current_page_idx, [])
        dims = self.pages_dims.setdefault(self.current_page_idx, [])
        next_id = max([b.id for b in boxes] + [d.id for d in dims], default=0) + 1

        analyzer = self.pages_analyzers.get(self.current_page_idx)
        if analyzer is not None and place_s.auto_box_size and place_s.match_drawing_font_size:
            uw, uh = analyzer.get_unified_box_size()
            bw, bh = float(uw), float(uh)
        else:
            bw = float(place_s.box_width_px)
            bh = float(place_s.box_height_px)
        bbox = BBox(max(0.0, x - bw / 2.0), max(0.0, y - bh / 2.0), bw, bh)

        # Only check overlap if analyzer already exists (never freeze UI building an analyzer just for 1 manual box)
        if analyzer is not None:
            raw_pix, ratio = analyzer.compute_overlap_ratio(bbox)
        else:
            raw_pix, ratio = 0, 0.0

        tb = TextBoxItem(
            id=next_id,
            dimension_id=None,
            bbox=bbox,
            text="",
            overlapping=raw_pix > 0,
            overlap_ratio=ratio,
            manual=True,
            visible=True,
        )
        boxes.append(tb)
        self.canvas.add_single_box_overlay(tb)
        self._refresh_table()
        self.canvas.focus_on_box(tb.id)
        if not keep_mode:
            self.lbl_status.setText(
                f"수동 글상자 #{tb.id} 추가됨 — 드래그로 이동하거나 우하단 파란 모서리로 크기를 조절하세요."
            )

    def _set_all_boxes_visible(self, visible: bool) -> None:
        boxes = self.pages_boxes.get(self.current_page_idx, [])
        for tb in boxes:
            tb.visible = visible
            self.canvas.update_box_item(tb)
        self._refresh_table()

    def _clear_current_page_boxes(self) -> None:
        self.pages_boxes[self.current_page_idx] = []
        dims = self.pages_dims.get(self.current_page_idx, [])
        self.canvas.set_overlays(dims, [], self.place_settings)
        self._refresh_table()

    # ------------------------------------------------------------------ Export & Project
    def _export_pdf(self, editable: bool = True) -> None:
        if self.doc is None:
            QMessageBox.information(self, "파일 없음", "먼저 도면 파일을 열어주세요.")
            return

        total_boxes = sum(
            sum(1 for b in blist if b.visible) for blist in self.pages_boxes.values()
        )
        if total_boxes == 0:
            QMessageBox.information(
                self,
                "저장할 글상자 없음",
                "먼저 '자동 인식 & 글상자 생성 (F5)'을 실행하거나 글상자를 추가해주세요.",
            )
            return

        _, place_s = self._sync_settings_from_ui()
        stem = os.path.splitext(self.doc.file_path)[0]
        suffix = "_boxes.pdf" if editable else "_boxes_print.pdf"
        default_path = stem + suffix

        title = (
            "PDF 저장 (편집 가능한 글상자 주석)"
            if editable
            else "인쇄용 PDF 저장 (글상자 도면 병합)"
        )
        out_path, _ = QFileDialog.getSaveFileName(self, title, default_path, "PDF 파일 (*.pdf)")
        if not out_path:
            return

        try:
            export_pdf_with_annotations(
                self.doc,
                self.pages_dims,
                self.pages_boxes,
                place_s,
                out_path,
                editable_annotations=editable,
            )
            self.lbl_status.setText(f"PDF 저장 완료: {out_path}")
            QMessageBox.information(
                self,
                "PDF 저장 완료",
                f"성공적으로 저장되었습니다!\n\n{out_path}\n\n"
                + (
                    "※ Acrobat / Edge / Chrome / Foxit 등 PDF 뷰어에서 각 글상자를 클릭하여\n"
                    "실측값이나 메모를 직접 입력하거나 위치를 이동할 수 있습니다."
                    if editable
                    else "※ 글상자가 도면에 병합되어 어떤 뷰어/프린터에서도 동일하게 출력됩니다."
                ),
            )
        except Exception as exc:
            QMessageBox.critical(self, "PDF 저장 오류", str(exc))

    def _export_image(self) -> None:
        if self.doc is None:
            QMessageBox.information(self, "파일 없음", "먼저 도면 파일을 열어주세요.")
            return

        _, place_s = self._sync_settings_from_ui()
        stem = os.path.splitext(self.doc.file_path)[0]
        default_path = stem + "_boxes.tif"
        out_path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "이미지 저장 (TIF / PNG)",
            default_path,
            "TIFF 도면 (전체 페이지, *.tif);;PNG 이미지 (현재 페이지, *.png)",
        )
        if not out_path:
            return

        try:
            if out_path.lower().endswith(".png") or "PNG" in selected_filter:
                if not out_path.lower().endswith(".png"):
                    out_path += ".png"
                loaded = self.doc.get_page(self.current_page_idx)
                export_flattened_png(
                    loaded,
                    self.pages_dims.get(self.current_page_idx, []),
                    self.pages_boxes.get(self.current_page_idx, []),
                    place_s,
                    out_path,
                )
            else:
                if not out_path.lower().endswith((".tif", ".tiff")):
                    out_path += ".tif"
                export_flattened_tif(
                    self.doc,
                    self.pages_dims,
                    self.pages_boxes,
                    place_s,
                    out_path,
                )
            self.lbl_status.setText(f"이미지 저장 완료: {out_path}")
            QMessageBox.information(self, "이미지 저장 완료", f"저장되었습니다:\n{out_path}")
        except Exception as exc:
            QMessageBox.critical(self, "이미지 저장 오류", str(exc))

    def _save_project(self) -> None:
        if self.doc is None:
            return
        _, place_s = self._sync_settings_from_ui()
        default_path = os.path.splitext(self.doc.file_path)[0] + ".ocrmeas.json"
        out_path, _ = QFileDialog.getSaveFileName(
            self, "작업 프로젝트 저장", default_path, "OCRmeas 프로젝트 (*.ocrmeas.json *.json)"
        )
        if not out_path:
            return
        try:
            save_project_json(
                self.doc.file_path, self.pages_dims, self.pages_boxes, place_s, out_path
            )
            self.lbl_status.setText(f"프로젝트 저장됨: {out_path}")
        except Exception as exc:
            QMessageBox.critical(self, "저장 오류", str(exc))

    def _load_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "작업 프로젝트 불러오기", "", "OCRmeas 프로젝트 (*.ocrmeas.json *.json)"
        )
        if not path:
            return
        try:
            src_file, p_dims, p_boxes = load_project_json(path)
            if src_file and os.path.isfile(src_file):
                self.open_file(src_file, auto_analyze=False)
            elif self.doc is None:
                QMessageBox.warning(
                    self,
                    "원본 도면 파일 없음",
                    f"원본 도면 파일을 찾을 수 없습니다:\n{src_file}\n먼저 도면 파일을 연 뒤 다시 불러와주세요.",
                )
                return

            self.pages_dims = p_dims
            self.pages_boxes = p_boxes
            if self.doc is not None:
                loaded = self.doc.get_page(self.current_page_idx)
                dims = self.pages_dims.get(self.current_page_idx, [])
                self.pages_analyzers[self.current_page_idx] = EmptySpaceAnalyzer(
                    loaded.image_bgr, dims, self.place_settings
                )
                self._load_current_page_to_view(fit=False)
            self.lbl_status.setText(f"프로젝트 불러옴: {os.path.basename(path)}")
        except Exception as exc:
            QMessageBox.critical(self, "불러오기 오류", str(exc))

    def _run_batch_folder(self) -> None:
        if self._is_busy():
            return

        in_dir = QFileDialog.getExistingDirectory(self, "일괄 처리할 도면 폴더 선택 (TIF / PDF)")
        if not in_dir:
            return

        files = sorted(
            os.path.join(in_dir, f)
            for f in os.listdir(in_dir)
            if os.path.splitext(f)[1].lower() in SUPPORTED_EXTENSIONS
            and not f.lower().endswith("_boxes.pdf")
        )
        if not files:
            QMessageBox.information(
                self, "도면 파일 없음", "선택한 폴더에 TIF 또는 PDF 도면 파일이 없습니다."
            )
            return

        out_dir = QFileDialog.getExistingDirectory(
            self, f"결과 PDF 저장 폴더 선택 (총 {len(files)}개 파일)", in_dir
        )
        if not out_dir:
            return

        det_s, place_s = self._sync_settings_from_ui()
        self._set_busy_ui(True)
        self.progress_bar.setValue(0)

        self._batch_worker = BatchWorker(
            files, out_dir, det_s, place_s, editable_pdf=True, parent=self
        )
        self._batch_worker.progress.connect(self._on_worker_progress)
        self._batch_worker.finished_batch.connect(self._on_batch_finished)
        self._batch_worker.start()

    def _on_batch_finished(self, ok: bool, msg: str) -> None:
        self._set_busy_ui(False)
        self.lbl_status.setText("일괄 처리 종료")
        if ok:
            QMessageBox.information(self, "일괄 처리 완료", msg)
        else:
            QMessageBox.warning(self, "일괄 처리 결과", msg)

    def closeEvent(self, event) -> None:
        self._cancel_running_task()
        if self.doc is not None:
            self.doc.close()
        super().closeEvent(event)
