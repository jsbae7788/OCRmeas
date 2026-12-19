from __future__ import annotations

import html
import io
import json
import os
import re
from dataclasses import asdict
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

from .document_loader import DrawingDocument, LoadedPage
from .models import BBox, DimensionItem, PlacementSettings, TextBoxItem
from .space_finder import EmptySpaceAnalyzer


def _rgb_to_pdf_color(rgb: Tuple[int, int, int]) -> Tuple[float, float, float]:
    return (
        max(0.0, min(1.0, rgb[0] / 255.0)),
        max(0.0, min(1.0, rgb[1] / 255.0)),
        max(0.0, min(1.0, rgb[2] / 255.0)),
    )


def _find_korean_ttf() -> Optional[str]:
    candidates = [
        r"C:\Windows\Fonts\malgun.ttf",
        r"C:\Windows\Fonts\malgunbd.ttf",
        r"C:\Windows\Fonts\NanumGothic.ttf",
        r"C:\Windows\Fonts\gulim.ttc",
        r"C:\Windows\Fonts\arial.ttf",
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


def _is_ascii_only(text: str) -> bool:
    return all(ord(ch) < 128 for ch in text)


def _load_pil_font(size_px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    ttf = _find_korean_ttf()
    if ttf:
        try:
            return ImageFont.truetype(ttf, max(8, int(size_px)))
        except Exception:
            pass
    return ImageFont.load_default()


def render_boxes_on_image(
    image_bgr: np.ndarray,
    dimensions: List[DimensionItem],
    text_boxes: List[TextBoxItem],
    settings: PlacementSettings,
    draw_dim_highlights: bool = False,
) -> np.ndarray:
    """Render text boxes (and optional leader lines) onto a copy of `image_bgr`."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    base = Image.fromarray(rgb).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    dim_map: Dict[int, DimensionItem] = {d.id: d for d in dimensions}
    border_rgba = (*settings.border_color, 255)
    fill_alpha = int(round(max(0.0, min(1.0, settings.fill_opacity)) * 255))
    fill_rgba = (*settings.fill_color, fill_alpha)
    text_rgba = (*settings.text_color, 255)
    leader_rgba = (*settings.border_color, 190)
    bw_px = max(1, int(round(settings.border_width_px)))

    if draw_dim_highlights:
        for d in dimensions:
            if not d.enabled:
                continue
            b = d.bbox
            draw.rectangle(
                [b.x1, b.y1, b.x2, b.y2],
                outline=(37, 99, 235, 190),
                fill=(37, 99, 235, 32),
                width=max(1, bw_px),
            )

    rep_char_px = (
        settings.effective_char_px
        if settings.effective_char_px > 0.0
        else EmptySpaceAnalyzer.estimate_representative_char_px(image_bgr, dimensions)
    )

    for tb in text_boxes:
        if not tb.visible:
            continue

        b = tb.bbox

        # Draw leader line first (underneath box)
        if settings.show_leader_line and tb.dimension_id in dim_map:
            dim = dim_map[tb.dimension_id]
            p1, p2 = EmptySpaceAnalyzer.compute_leader_endpoints(dim.bbox, b)
            draw.line([p1, p2], fill=leader_rgba, width=max(1, bw_px))
            # Small dot on dimension side
            r = max(2.0, bw_px * 1.4)
            draw.ellipse([p1[0] - r, p1[1] - r, p1[0] + r, p1[1] + r], fill=leader_rgba)

        # Draw text box rectangle
        draw.rectangle(
            [b.x1, b.y1, b.x2, b.y2],
            fill=fill_rgba,
            outline=border_rgba,
            width=bw_px,
        )

        # Draw box text centered vertically, padded horizontally
        if tb.text:
            if settings.match_drawing_font_size and rep_char_px > 0.0:
                font_px = max(9, min(int(round(rep_char_px * 1.26)), int(round(b.h * 0.82))))
            else:
                font_px = max(10, int(round(min(b.h * 0.76, settings.font_size_pt * 1.45))))
            font = _load_pil_font(font_px)
            try:
                tb_bounds = draw.textbbox((0, 0), tb.text, font=font)
                tw = tb_bounds[2] - tb_bounds[0]
                th = tb_bounds[3] - tb_bounds[1]
                # Shrink font if text is wider than box
                while tw > b.w - 8 and font_px > 9:
                    font_px -= 1
                    font = _load_pil_font(font_px)
                    tb_bounds = draw.textbbox((0, 0), tb.text, font=font)
                    tw = tb_bounds[2] - tb_bounds[0]
                    th = tb_bounds[3] - tb_bounds[1]
                tx = b.x1 + max(4.0, (b.w - tw) / 2.0) - tb_bounds[0]
                ty = b.y1 + max(2.0, (b.h - th) / 2.0) - tb_bounds[1]
            except Exception:
                tx = b.x1 + 5
                ty = b.y1 + 4
            draw.text((tx, ty), tb.text, fill=text_rgba, font=font)

    composed = Image.alpha_composite(base, overlay).convert("RGB")
    return cv2.cvtColor(np.array(composed, dtype=np.uint8), cv2.COLOR_RGB2BGR)


def export_pdf_with_annotations(
    doc: DrawingDocument,
    pages_dims: Dict[int, List[DimensionItem]],
    pages_boxes: Dict[int, List[TextBoxItem]],
    settings: PlacementSettings,
    output_path: str,
    editable_annotations: bool = True,
) -> str:
    """Export all pages to a PDF with editable FreeText annotations (or flattened graphics).

    - If the source is a PDF, vector geometry is preserved intact and FreeText
      annotations are added directly onto the original pages.
    - If the source is a TIF/TIFF, each page is embedded cleanly at its native
      resolution/DPI into a PDF and FreeText annotations are added on top.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    if doc.source_type == "pdf":
        out_pdf = pymupdf.open(doc.file_path)
    else:
        out_pdf = pymupdf.open()
        for p_idx in range(doc.page_count):
            loaded = doc.get_page(p_idx)
            page_w_pt = loaded.pdf_width_pt
            page_h_pt = loaded.pdf_height_pt
            pdf_page = out_pdf.new_page(width=page_w_pt, height=page_h_pt)

            # Encode page image losslessly as PNG in memory
            ok, png_buf = cv2.imencode(".png", loaded.image_bgr)
            if not ok:
                raise RuntimeError(f"페이지 {p_idx + 1} 이미지 인코딩에 실패했습니다.")
            pdf_page.insert_image(pdf_page.rect, stream=png_buf.tobytes())

    border_col = _rgb_to_pdf_color(settings.border_color)
    fill_col = _rgb_to_pdf_color(settings.fill_color)
    text_col = _rgb_to_pdf_color(settings.text_color)

    try:
        freetext_xrefs: List[int] = []
        for p_idx in range(doc.page_count):
            boxes = [tb for tb in pages_boxes.get(p_idx, []) if tb.visible]
            if not boxes:
                continue

            dims = pages_dims.get(p_idx, [])
            dim_map = {d.id: d for d in dims}
            loaded = doc.get_page(p_idx)
            img_h, img_w = loaded.image_bgr.shape[:2]
            pdf_page = out_pdf[p_idx]
            prect = pdf_page.rect

            sx = prect.width / float(img_w)
            sy = prect.height / float(img_h)
            scale_avg = (sx + sy) * 0.5

            def to_pdf_pt(x_px: float, y_px: float) -> pymupdf.Point:
                return pymupdf.Point(prect.x0 + x_px * sx, prect.y0 + y_px * sy)

            def to_pdf_rect(bbox: BBox) -> pymupdf.Rect:
                return pymupdf.Rect(
                    prect.x0 + bbox.x1 * sx,
                    prect.y0 + bbox.y1 * sy,
                    prect.x0 + bbox.x2 * sx,
                    prect.y0 + bbox.y2 * sy,
                )

            border_w_pt = max(0.6, settings.border_width_px * scale_avg)
            page_rep_char_px = EmptySpaceAnalyzer.estimate_representative_char_px(
                loaded.image_bgr, dims
            )
            if page_rep_char_px <= 0.0 and settings.effective_char_px > 0.0:
                page_rep_char_px = settings.effective_char_px
            # Representative drawing dimension cap-height converted to PDF points (~1.24x for em-size)
            auto_font_pt = (page_rep_char_px * sy) * 1.24 if page_rep_char_px > 0.0 else 0.0

            def _compute_pdf_fontsize(rect_p: pymupdf.Rect, text_str: str) -> float:
                if settings.match_drawing_font_size and auto_font_pt > 0.0:
                    target = auto_font_pt
                else:
                    target = float(settings.font_size_pt)
                fs = min(target, max(6.0, rect_p.height * 0.80))
                # Prevent horizontal overflow for wider Korean labels in narrow boxes
                if text_str.strip():
                    est_char_w = 0.92 if not _is_ascii_only(text_str) else 0.62
                    max_fs_by_w = (rect_p.width - 4.0) / max(1.0, len(text_str) * est_char_w)
                    fs = min(fs, max(5.5, max_fs_by_w))
                return max(5.5, fs)

            for tb in boxes:
                rect_pt = to_pdf_rect(tb.bbox)
                # Ensure minimum readable PDF rect
                if rect_pt.width < 8 or rect_pt.height < 6:
                    continue

                if editable_annotations:
                    # Optional leader line annotation connecting dimension to text box
                    if settings.show_leader_line and tb.dimension_id in dim_map:
                        dim = dim_map[tb.dimension_id]
                        p1_px, p2_px = EmptySpaceAnalyzer.compute_leader_endpoints(dim.bbox, tb.bbox)
                        p1_pt = to_pdf_pt(p1_px[0], p1_px[1])
                        p2_pt = to_pdf_pt(p2_px[0], p2_px[1])
                        line_annot = pdf_page.add_line_annot(p1_pt, p2_pt)
                        line_annot.set_colors(stroke=border_col)
                        line_annot.set_border(width=max(0.5, border_w_pt * 0.85))
                        line_annot.set_line_ends(pymupdf.PDF_ANNOT_LE_CIRCLE, pymupdf.PDF_ANNOT_LE_NONE)
                        line_annot.set_opacity(0.85)
                        line_annot.update()

                    # Editable standard PDF FreeText Annotation (글상자)
                    # Pass `text_color` (blue) so both /DA (live editing) and text rendering are blue,
                    # then patch only the stroke color (`RG`) in each AP/N stream right before saving
                    # so every box border stays red while text contents stay vivid blue.
                    display_text = tb.text if tb.text else " "
                    fontname = "helv" if _is_ascii_only(display_text) else "korea"
                    fontsize_pt = _compute_pdf_fontsize(rect_pt, display_text)
                    annot = pdf_page.add_freetext_annot(
                        rect_pt,
                        display_text,
                        fontsize=fontsize_pt,
                        fontname=fontname,
                        text_color=text_col,
                        fill_color=fill_col,
                        border_width=border_w_pt,
                        opacity=float(settings.fill_opacity),
                        align=pymupdf.TEXT_ALIGN_CENTER,
                        richtext=False,
                    )
                    # Add helpful metadata/title in PDF annotation
                    if tb.dimension_id in dim_map:
                        d_item = dim_map[tb.dimension_id]
                        annot.set_info(
                            title="OCRmeas",
                            subject=f"[{d_item.category}] #{tb.dimension_id}: {d_item.text}",
                        )
                    else:
                        annot.set_info(title="OCRmeas", subject=f"Box #{tb.id}")
                    freetext_xrefs.append(annot.xref)
                else:
                    # Flattened vector drawing directly onto PDF page content
                    shape = pdf_page.new_shape()
                    if settings.show_leader_line and tb.dimension_id in dim_map:
                        dim = dim_map[tb.dimension_id]
                        p1_px, p2_px = EmptySpaceAnalyzer.compute_leader_endpoints(dim.bbox, tb.bbox)
                        p1_pt = to_pdf_pt(p1_px[0], p1_px[1])
                        p2_pt = to_pdf_pt(p2_px[0], p2_px[1])
                        shape.draw_line(p1_pt, p2_pt)
                        shape.finish(color=border_col, width=max(0.5, border_w_pt * 0.85))
                        shape.draw_circle(p1_pt, max(1.2, border_w_pt * 1.1))
                        shape.finish(color=border_col, fill=border_col)

                    shape.draw_rect(rect_pt)
                    shape.finish(
                        color=border_col,
                        fill=fill_col,
                        width=border_w_pt,
                        fill_opacity=float(settings.fill_opacity),
                    )
                    shape.commit()

                    if tb.text:
                        fontsize_pt = _compute_pdf_fontsize(rect_pt, tb.text)
                        fontname = "helv" if _is_ascii_only(tb.text) else "korea"
                        pdf_page.insert_textbox(
                            rect_pt,
                            tb.text,
                            fontsize=fontsize_pt,
                            fontname=fontname,
                            color=text_col,
                            align=pymupdf.TEXT_ALIGN_CENTER,
                        )

        # Patch AP/N border stroke color (`RG`) after all annotations/info updates complete
        if freetext_xrefs:
            bc_str = f"{border_col[0]:.4f} {border_col[1]:.4f} {border_col[2]:.4f} RG"
            for axref in freetext_xrefs:
                try:
                    ap_key = out_pdf.xref_get_key(axref, "AP/N")
                    if ap_key[0] == "xref":
                        ap_xref = int(ap_key[1].split()[0])
                        raw_stream = out_pdf.xref_stream(ap_xref).decode("latin1")
                        patched = re.sub(
                            r"[0-9.]+\s+[0-9.]+\s+[0-9.]+\s+RG",
                            bc_str,
                            raw_stream,
                            count=1,
                        )
                        if patched != raw_stream:
                            out_pdf.update_stream(ap_xref, patched.encode("latin1"))
                except Exception:
                    pass

        out_pdf.save(output_path, garbage=3, deflate=True)
    finally:
        out_pdf.close()

    return output_path


def export_flattened_tif(
    doc: DrawingDocument,
    pages_dims: Dict[int, List[DimensionItem]],
    pages_boxes: Dict[int, List[TextBoxItem]],
    settings: PlacementSettings,
    output_path: str,
) -> str:
    """Export all pages with drawn text boxes into a multi-page LZW TIFF file."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    pil_pages: List[Image.Image] = []
    dpi_first = (200.0, 200.0)
    for p_idx in range(doc.page_count):
        loaded = doc.get_page(p_idx)
        if p_idx == 0:
            dpi_first = (loaded.dpi_x, loaded.dpi_y)
        rendered_bgr = render_boxes_on_image(
            loaded.image_bgr,
            pages_dims.get(p_idx, []),
            pages_boxes.get(p_idx, []),
            settings,
        )
        rgb = cv2.cvtColor(rendered_bgr, cv2.COLOR_BGR2RGB)
        pil_pages.append(Image.fromarray(rgb))

    if not pil_pages:
        raise RuntimeError("내보낼 페이지가 없습니다.")

    if len(pil_pages) == 1:
        pil_pages[0].save(
            output_path,
            format="TIFF",
            compression="tiff_lzw",
            dpi=dpi_first,
        )
    else:
        pil_pages[0].save(
            output_path,
            format="TIFF",
            compression="tiff_lzw",
            dpi=dpi_first,
            save_all=True,
            append_images=pil_pages[1:],
        )
    return output_path


def export_flattened_png(
    page: LoadedPage,
    dimensions: List[DimensionItem],
    text_boxes: List[TextBoxItem],
    settings: PlacementSettings,
    output_path: str,
) -> str:
    """Export a single page with drawn text boxes as PNG."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    rendered_bgr = render_boxes_on_image(page.image_bgr, dimensions, text_boxes, settings)
    ok, buf = cv2.imencode(".png", rendered_bgr)
    if not ok:
        raise RuntimeError("PNG 인코딩에 실패했습니다.")
    with open(output_path, "wb") as f:
        f.write(buf.tobytes())
    return output_path


def save_project_json(
    source_file: str,
    pages_dims: Dict[int, List[DimensionItem]],
    pages_boxes: Dict[int, List[TextBoxItem]],
    settings: PlacementSettings,
    output_path: str,
) -> str:
    payload = {
        "version": 1,
        "source_file": source_file,
        "placement_settings": asdict(settings),
        "pages": {
            str(p_idx): {
                "dimensions": [d.to_dict() for d in pages_dims.get(p_idx, [])],
                "text_boxes": [tb.to_dict() for tb in pages_boxes.get(p_idx, [])],
            }
            for p_idx in sorted(set(pages_dims.keys()) | set(pages_boxes.keys()))
        },
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return output_path


def load_project_json(
    json_path: str,
) -> Tuple[str, Dict[int, List[DimensionItem]], Dict[int, List[TextBoxItem]]]:
    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    source_file = str(payload.get("source_file", ""))
    pages_dims: Dict[int, List[DimensionItem]] = {}
    pages_boxes: Dict[int, List[TextBoxItem]] = {}
    for p_str, p_obj in payload.get("pages", {}).items():
        p_idx = int(p_str)
        pages_dims[p_idx] = [DimensionItem.from_dict(d) for d in p_obj.get("dimensions", [])]
        pages_boxes[p_idx] = [TextBoxItem.from_dict(b) for b in p_obj.get("text_boxes", [])]

    return source_file, pages_dims, pages_boxes
