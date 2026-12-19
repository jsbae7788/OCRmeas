"""End-to-end verification tests for OCRmeas including dimensions, taps, tap depths, R, and C."""

from __future__ import annotations

import os
import sys

import pymupdf
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from core.dimension_detector import (
    DimensionDetector,
    extract_dimension_tokens,
    is_dimension_text,
)
from core.document_loader import DrawingDocument
from core.exporter import (
    export_flattened_tif,
    export_pdf_with_annotations,
    load_project_json,
    save_project_json,
)
from core.models import DetectionSettings, PlacementSettings
from core.space_finder import EmptySpaceAnalyzer


def _load_font(size: int):
    for p in (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\malgun.ttf"):
        if os.path.isfile(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def create_sample_tif(out_path: str) -> str:
    """Create a realistic engineering drawing TIF with dimensions, taps, tap depths, R, and C."""
    w, h = 2400, 1650
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Outer drawing border & title block (bottom-right)
    draw.rectangle([50, 50, w - 50, h - 50], outline=(0, 0, 0), width=4)
    draw.rectangle([w - 620, h - 250, w - 50, h - 50], outline=(0, 0, 0), width=3)
    f_tb = _load_font(24)
    draw.text((w - 590, h - 220), "PART: BRACKET-A01", fill=(0, 0, 0), font=f_tb)
    draw.text((w - 590, h - 175), "DATE: 2026-12-19", fill=(0, 0, 0), font=f_tb)
    draw.text((w - 590, h - 130), "SCALE 1:2   DWG 998877", fill=(0, 0, 0), font=f_tb)

    # Mechanical part geometry (plate with chamfered corner, fillet, step, and 2 tapped holes)
    part_poly = [
        (400, 440),
        (1450, 440),
        (1450, 720),
        (1240, 720),
        (1240, 1080),
        (400, 1080),
    ]
    draw.polygon(part_poly, outline=(0, 0, 0), width=5)

    # Two tapped holes + blue centerlines
    for cx, cy, r in [(620, 760, 82), (990, 760, 58)]:
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(0, 0, 0), width=4)
        draw.ellipse([cx - r + 10, cy - r + 10, cx + r - 10, cy + r - 10], outline=(80, 80, 80), width=2)
        draw.line([cx - r - 25, cy, cx + r + 25, cy], fill=(30, 80, 200), width=2)
        draw.line([cx, cy - r - 25, cx, cy + r + 25], fill=(30, 80, 200), width=2)

    f_dim = _load_font(36)
    f_small = _load_font(30)

    # 1) Top overall width: 100.0
    draw.line([400, 430, 400, 290], fill=(40, 40, 40), width=2)
    draw.line([1450, 430, 1450, 290], fill=(40, 40, 40), width=2)
    draw.line([400, 310, 1450, 310], fill=(40, 40, 40), width=2)
    draw.text((880, 260), "100.0", fill=(0, 0, 0), font=f_dim)

    # 2) Bottom width: 80.0
    draw.line([400, 1090, 400, 1220], fill=(40, 40, 40), width=2)
    draw.line([1240, 1090, 1240, 1220], fill=(40, 40, 40), width=2)
    draw.line([400, 1200, 1240, 1200], fill=(40, 40, 40), width=2)
    draw.text((770, 1212), "80.0", fill=(0, 0, 0), font=f_dim)

    # 3) Vertical height on left: 60.0
    draw.line([390, 440, 240, 440], fill=(40, 40, 40), width=2)
    draw.line([390, 1080, 240, 1080], fill=(40, 40, 40), width=2)
    draw.line([260, 440, 260, 1080], fill=(40, 40, 40), width=2)
    txt_img = Image.new("RGBA", (180, 60), (255, 255, 255, 0))
    ImageDraw.Draw(txt_img).text((10, 6), "60.0", fill=(0, 0, 0, 255), font=f_dim)
    rot_txt = txt_img.rotate(90, expand=True)
    img.paste(rot_txt, (195, 680), rot_txt)

    # 4) Tap + Tap Depth callout on Hole 1: "4-M6x1.0 DP12"
    draw.line([620 + 60, 760 - 60, 740, 560], fill=(40, 40, 40), width=2)
    draw.line([740, 560, 1060, 560], fill=(40, 40, 40), width=2)
    draw.text((750, 518), "4-M6x1.0 DP12", fill=(0, 0, 0), font=f_small)

    # 5) Tap + Tap Depth on Hole 2 (separate lines): "2-M4 TAP" and "DP10"
    draw.line([990 + 45, 760 + 45, 1080, 885], fill=(40, 40, 40), width=2)
    draw.line([1080, 885, 1220, 885], fill=(40, 40, 40), width=2)
    draw.text((1085, 845), "2-M4 TAP", fill=(0, 0, 0), font=f_small)
    draw.text((1085, 895), "DP10", fill=(0, 0, 0), font=f_small)

    # 6) R-value callout on inner step corner: "R2.5" and "4-R3"
    draw.line([1240, 720, 1340, 840], fill=(40, 40, 40), width=2)
    draw.text((1350, 825), "R2.5", fill=(0, 0, 0), font=f_small)

    draw.line([1450, 440, 1570, 355], fill=(40, 40, 40), width=2)
    draw.text((1580, 330), "4-R3", fill=(0, 0, 0), font=f_small)

    # 7) C-value (Chamfer) callouts: "C1.5" and "C0.5"
    draw.line([400, 1080, 315, 1170], fill=(40, 40, 40), width=2)
    draw.text((225, 1175), "C1.5", fill=(0, 0, 0), font=f_small)

    draw.line([1450, 720, 1580, 720], fill=(40, 40, 40), width=2)
    draw.text((1590, 700), "C0.5", fill=(0, 0, 0), font=f_small)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img.save(out_path, format="TIFF", compression="tiff_lzw", dpi=(200, 200))
    return out_path


def create_sample_pdf(out_path: str) -> str:
    """Create a vector CAD-style PDF drawing with dimensions, taps, tap depths, R, and C."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    doc = pymupdf.open()
    page = doc.new_page(width=842, height=595)  # A4 landscape

    shape = page.new_shape()
    shape.draw_rect(pymupdf.Rect(20, 20, 822, 575))
    shape.finish(color=(0, 0, 0), width=1.5)
    shape.draw_rect(pymupdf.Rect(610, 495, 822, 575))
    shape.finish(color=(0, 0, 0), width=1.0)

    shape.draw_rect(pymupdf.Rect(140, 150, 560, 410))
    shape.finish(color=(0, 0, 0), width=2.0)

    shape.draw_circle(pymupdf.Point(250, 280), 38)
    shape.finish(color=(0, 0, 0), width=1.5)
    shape.draw_circle(pymupdf.Point(440, 280), 26)
    shape.finish(color=(0, 0, 0), width=1.5)

    shape.draw_line(pymupdf.Point(140, 110), pymupdf.Point(560, 110))
    shape.draw_line(pymupdf.Point(140, 150), pymupdf.Point(140, 102))
    shape.draw_line(pymupdf.Point(560, 150), pymupdf.Point(560, 102))
    shape.finish(color=(0.2, 0.2, 0.2), width=0.8)

    shape.draw_line(pymupdf.Point(100, 150), pymupdf.Point(100, 410))
    shape.draw_line(pymupdf.Point(140, 150), pymupdf.Point(92, 150))
    shape.draw_line(pymupdf.Point(140, 410), pymupdf.Point(92, 410))
    shape.finish(color=(0.2, 0.2, 0.2), width=0.8)
    shape.commit()

    page.insert_text(pymupdf.Point(330, 103), "120.0", fontsize=14, fontname="helv")
    page.insert_text(pymupdf.Point(220, 225), "R15", fontsize=13, fontname="helv")
    page.insert_text(pymupdf.Point(395, 232), "4-M8x1.25 DP15", fontsize=12, fontname="helv")
    page.insert_text(pymupdf.Point(325, 442), "45.5", fontsize=14, fontname="helv")
    page.insert_text(pymupdf.Point(580, 285), "C2.5", fontsize=13, fontname="helv")
    page.insert_text(pymupdf.Point(580, 185), "2-M5 TAP", fontsize=12, fontname="helv")
    page.insert_text(pymupdf.Point(92, 295), "65.0", fontsize=14, fontname="helv", rotate=90)

    # Title block non-dimension text (should be excluded)
    page.insert_text(pymupdf.Point(625, 525), "PART NO: 123456", fontsize=10, fontname="helv")
    page.insert_text(pymupdf.Point(625, 545), "DATE: 2026-12-19", fontsize=10, fontname="helv")
    page.insert_text(pymupdf.Point(625, 565), "SCALE 1:1", fontsize=10, fontname="helv")

    doc.save(out_path)
    doc.close()
    return out_path


def test_dimension_parser() -> None:
    # Single tokens
    single_cases = [
        ("10", "치수"),
        ("25.5", "치수"),
        ("Ø12", "치수"),
        ("±0.1", "치수"),
        ("25±0.05", "치수"),
        ("45°", "치수"),
        ("M6", "탭"),
        ("4-M6x1.0", "탭"),
        ("2-M4 TAP", "탭"),
        ("M8x1.25-6H", "탭"),
        ("PT1/8", "탭"),
        ("G1/4", "탭"),
        ("DP12", "탭깊이"),
        ("DP.8", "탭깊이"),
        ("DEEP 15", "탭깊이"),
        ("DEPTH 10", "탭깊이"),
        ("깊이12", "탭깊이"),
        ("↓10", "탭깊이"),
        ("R2", "R값"),
        ("R0.5", "R값"),
        ("4-R3", "R값"),
        ("SR10", "R값"),
        ("R1.5 TYP", "R값"),
        ("R0.5 MAX", "R값"),
        ("C1", "C값"),
        ("C0.5", "C값"),
        ("4-C1.5", "C값"),
        ("C1x45°", "C값"),
        ("0.5×45°", "C값"),
        ("CH1", "C값"),
    ]
    for txt, expected_cat in single_cases:
        toks = extract_dimension_tokens(txt, include_symbols=True, split_tap_depth=True)
        assert len(toks) == 1, f"Expected 1 token for {txt!r}, got {toks}"
        assert toks[0][1] == expected_cat, f"Expected {expected_cat} for {txt!r}, got {toks[0][1]}"

    # Combined Tap + Tap Depth splitting!
    compound_cases = [
        ("4-M6x1.0 DP12", [("4-M6x1.0", "탭"), ("DP12", "탭깊이")]),
        ("M8 TAP DEEP 15", [("M8 TAP", "탭"), ("DEEP 15", "탭깊이")]),
        ("2-M5 ↓10", [("2-M5", "탭"), ("↓10", "탭깊이")]),
        ("M6x1.0 깊이12", [("M6x1.0", "탭"), ("깊이12", "탭깊이")]),
        ("4-M4 TAP, DP8", [("4-M4 TAP", "탭"), ("DP8", "탭깊이")]),
        ("Ø8.5 DP12", [("Ø8.5", "치수"), ("DP12", "탭깊이")]),
    ]
    for raw, expected in compound_cases:
        toks = extract_dimension_tokens(raw, include_symbols=True, split_tap_depth=True)
        got = [(t[0], t[1]) for t in toks]
        assert got == expected, f"For {raw!r}: expected {expected}, got {got}"

    # Non-dimensions
    negatives = ["2026-12-19", "1:2", "BRACKET", "PART-A01", "123456", "ALL DIMENSIONS", "SCALE 1:2"]
    for n in negatives:
        assert not is_dimension_text(n, True), f"Expected non-dimension: {n}"
    print("[PASS] test_dimension_parser (dimensions + tap + depth + R + C + splitting)")


def test_full_tif_pipeline() -> None:
    samples_dir = os.path.join(ROOT_DIR, "samples")
    tif_path = create_sample_tif(os.path.join(samples_dir, "sample_drawing.tif"))
    out_pdf = os.path.join(ROOT_DIR, "tests", "_out_tif_boxes.pdf")
    out_tif = os.path.join(ROOT_DIR, "tests", "_out_tif_boxes.tif")
    out_json = os.path.join(ROOT_DIR, "tests", "_out_tif_project.ocrmeas.json")

    det_s = DetectionSettings(
        mode="ocr_only",
        detect_vertical=True,
        exclude_title_block=True,
        split_tap_depth=True,
    )
    place_s = PlacementSettings(label_template="index", show_leader_line=True)

    detector = DimensionDetector()
    with DrawingDocument(tif_path) as doc:
        page = doc.get_page(0)
        dims = detector.detect(doc, page, det_s)
        summary = [(d.id, d.category, d.text) for d in dims]
        print(f"  TIF detected ({len(dims)}): {summary}")

        cats = {d.category for d in dims}
        for req_cat in ("치수", "탭", "탭깊이", "R값", "C값"):
            assert req_cat in cats, f"Missing category {req_cat} in TIF detections: {summary}"

        analyzer = EmptySpaceAnalyzer(page.image_bgr, dims, place_s)
        boxes = analyzer.place_all()
        assert len(boxes) == len(dims)

        for tb in boxes:
            raw_pix, _ = analyzer.compute_overlap_ratio(tb.bbox)
            assert raw_pix == 0, f"Box #{tb.id} overlapped drawing geometry ({raw_pix} px)"
            assert not tb.overlapping
            assert tb.dimension_id is not None

        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                assert not boxes[i].bbox.intersects(boxes[j].bbox, padding=1.0), (
                    f"Boxes #{boxes[i].id} and #{boxes[j].id} overlap!"
                )

        export_pdf_with_annotations(doc, {0: dims}, {0: boxes}, place_s, out_pdf, editable_annotations=True)
        export_flattened_tif(doc, {0: dims}, {0: boxes}, place_s, out_tif)
        save_project_json(tif_path, {0: dims}, {0: boxes}, place_s, out_json)

    with pymupdf.open(out_pdf) as check_pdf:
        p0 = check_pdf[0]
        annots = list(p0.annots() or [])
        ft_annots = [a for a in annots if a.type[1] == "FreeText"]
        line_annots = [a for a in annots if a.type[1] == "Line"]
        assert len(ft_annots) == len(boxes)
        assert len(line_annots) == len(boxes)
        print(f"  TIF -> PDF verified: {len(ft_annots)} FreeText boxes + {len(line_annots)} leader lines")

    src, ldims, lboxes = load_project_json(out_json)
    assert src == tif_path and len(ldims[0]) == len(dims) and len(lboxes[0]) == len(boxes)

    for f in (out_pdf, out_tif, out_json):
        if os.path.exists(f):
            os.remove(f)
    print("[PASS] test_full_tif_pipeline")


def test_full_pdf_pipeline() -> None:
    samples_dir = os.path.join(ROOT_DIR, "samples")
    pdf_path = create_sample_pdf(os.path.join(samples_dir, "sample_drawing.pdf"))
    out_pdf = os.path.join(ROOT_DIR, "tests", "_out_pdf_boxes.pdf")
    out_flat_pdf = os.path.join(ROOT_DIR, "tests", "_out_pdf_flat.pdf")

    det_s = DetectionSettings(
        mode="auto",
        detect_vertical=True,
        exclude_title_block=True,
        split_tap_depth=True,
    )
    place_s = PlacementSettings(label_template="index", show_leader_line=True)

    detector = DimensionDetector()
    with DrawingDocument(pdf_path, pdf_dpi=220) as doc:
        page = doc.get_page(0)
        dims = detector.detect(doc, page, det_s)
        summary = [(d.id, d.category, d.text) for d in dims]
        print(f"  PDF detected ({len(dims)}): {summary}")

        cats = {d.category for d in dims}
        for req_cat in ("치수", "탭", "탭깊이", "R값", "C값"):
            assert req_cat in cats, f"Missing category {req_cat} in PDF detections: {summary}"

        analyzer = EmptySpaceAnalyzer(page.image_bgr, dims, place_s)
        boxes = analyzer.place_all()
        assert len(boxes) == len(dims)

        for tb in boxes:
            raw_pix, _ = analyzer.compute_overlap_ratio(tb.bbox)
            assert raw_pix == 0, f"PDF Box #{tb.id} overlapped geometry ({raw_pix} px)"

        boxes[0].text = "실측:120.02"
        export_pdf_with_annotations(doc, {0: dims}, {0: boxes}, place_s, out_pdf, editable_annotations=True)
        export_pdf_with_annotations(doc, {0: dims}, {0: boxes}, place_s, out_flat_pdf, editable_annotations=False)

    with pymupdf.open(out_pdf) as check_pdf:
        p0 = check_pdf[0]
        annots = list(p0.annots() or [])
        ft_annots = [a for a in annots if a.type[1] == "FreeText"]
        line_annots = [a for a in annots if a.type[1] == "Line"]
        assert len(ft_annots) == len(boxes)
        assert len(line_annots) == len(boxes)
        print(f"  PDF -> PDF verified: {len(ft_annots)} FreeText boxes + {len(line_annots)} leader lines")

    for f in (out_pdf, out_flat_pdf):
        if os.path.exists(f):
            os.remove(f)
    print("[PASS] test_full_pdf_pipeline")


if __name__ == "__main__":
    test_dimension_parser()
    test_full_tif_pipeline()
    test_full_pdf_pipeline()
    print("\nALL TESTS PASSED SUCCESSFULLY!")
