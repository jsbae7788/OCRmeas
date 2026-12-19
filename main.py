"""OCRmeas — Automatic Drawing Dimension Text-Box Generator.

Supports TIF/TIFF (including multi-page) and PDF engineering drawings.
Detects dimension numbers and automatically places editable text boxes in
clean empty spaces without covering drawing geometry.
"""

from __future__ import annotations

import argparse
import os
import sys

# Ensure project root is on sys.path regardless of working directory
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# When launched via pythonw.exe (windowless), stdout/stderr can be None.
# Redirect them to os.devnull so third-party loggers (e.g. RapidOCR) never crash.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")


def run_cli(args: argparse.Namespace) -> int:
    """Headless CLI mode for quick automation or batch scripting."""
    from core.dimension_detector import DimensionDetector
    from core.document_loader import DrawingDocument
    from core.exporter import export_flattened_tif, export_pdf_with_annotations
    from core.models import DetectionSettings, PlacementSettings
    from core.space_finder import EmptySpaceAnalyzer

    det_s = DetectionSettings(
        mode=args.mode,
        detect_vertical=not args.no_vertical,
        exclude_title_block=not args.include_title_block,
        pdf_render_dpi=args.dpi,
    )
    place_s = PlacementSettings(
        label_template=args.label,
        show_leader_line=not args.no_leader,
        ink_clearance_px=args.clearance,
        max_search_radius_px=args.radius,
    )

    in_path = os.path.abspath(args.input)
    out_path = args.output
    if not out_path:
        stem = os.path.splitext(in_path)[0]
        out_path = stem + ("_boxes.tif" if args.format == "tif" else "_boxes.pdf")

    detector = DimensionDetector()
    with DrawingDocument(in_path, pdf_dpi=det_s.pdf_render_dpi) as doc:
        pages_dims = {}
        pages_boxes = {}
        for p_idx in range(doc.page_count):
            loaded = doc.get_page(p_idx)
            dims = detector.detect(doc, loaded, det_s)
            analyzer = EmptySpaceAnalyzer(loaded.image_bgr, dims, place_s)
            boxes = analyzer.place_all()
            pages_dims[p_idx] = dims
            pages_boxes[p_idx] = boxes
            clean = sum(1 for b in boxes if not b.overlapping)
            print(
                f"[Page {p_idx + 1}/{doc.page_count}] "
                f"Detected {len(dims)} dimensions, placed {len(boxes)} boxes ({clean} zero-overlap)"
            )

        if args.format == "tif":
            export_flattened_tif(doc, pages_dims, pages_boxes, place_s, out_path)
        else:
            export_pdf_with_annotations(
                doc,
                pages_dims,
                pages_boxes,
                place_s,
                out_path,
                editable_annotations=(not args.flatten),
            )
    print(f"Saved: {out_path}")
    return 0


def run_gui(initial_file: str | None = None) -> int:
    from PyQt6.QtWidgets import QApplication, QMessageBox
    from ui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("OCRmeas")
    try:
        win = MainWindow(initial_file=initial_file)
        win.show()
        return app.exec()
    except Exception as exc:
        QMessageBox.critical(None, "OCRmeas 실행 오류", f"프로그램 실행 중 오류가 발생했습니다:\n\n{exc}")
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="OCRmeas — 도면 치수 인식 및 빈 공간 글상자 자동 생성기"
    )
    parser.add_argument("input", nargs="?", help="열거나 처리할 TIF/PDF 도면 파일 경로")
    parser.add_argument("--cli", action="store_true", help="GUI 없이 명령줄에서 즉시 처리")
    parser.add_argument("-o", "--output", help="CLI 모드 출력 파일 경로")
    parser.add_argument(
        "--format", choices=["pdf", "tif"], default="pdf", help="CLI 출력 형식 (기본: pdf)"
    )
    parser.add_argument(
        "--flatten", action="store_true", help="PDF 저장 시 편집 주석 대신 도면에 직접 병합"
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "ocr_only", "pdf_text_only"],
        default="auto",
        help="치수 인식 방식",
    )
    parser.add_argument(
        "--label",
        choices=["empty", "index", "dimension", "index_dim"],
        default="empty",
        help="글상자 기본 내용",
    )
    parser.add_argument("--dpi", type=int, default=200, help="PDF 렌더링 해상도 (기본: 200)")
    parser.add_argument("--clearance", type=int, default=5, help="도면 형상 안전 여백(px)")
    parser.add_argument("--radius", type=int, default=320, help="최대 빈 공간 탐색 반경(px)")
    parser.add_argument("--no-vertical", action="store_true", help="세로 치수 인식 끄기")
    parser.add_argument("--no-leader", action="store_true", help="지시선 숨기기")
    parser.add_argument("--include-title-block", action="store_true", help="표제란도 인식 대상에 포함")

    args = parser.parse_args()
    if args.cli:
        if not args.input:
            parser.error("--cli 모드에서는 입력 도면 파일(TIF 또는 PDF)을 지정해야 합니다.")
        return run_cli(args)

    return run_gui(initial_file=args.input)


if __name__ == "__main__":
    raise SystemExit(main())
