from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageSequence


SUPPORTED_EXTENSIONS = {".tif", ".tiff", ".pdf"}


@dataclass
class LoadedPage:
    """Rendered page image and coordinate metadata."""

    page_index: int
    image_bgr: np.ndarray  # OpenCV BGR uint8 image
    dpi_x: float
    dpi_y: float
    pdf_width_pt: float = 0.0
    pdf_height_pt: float = 0.0
    source_type: str = "tif"  # "tif" or "pdf"


class DrawingDocument:
    """Unified loader for multi-page TIF/TIFF and PDF engineering drawings."""

    def __init__(self, file_path: str, pdf_dpi: int = 200) -> None:
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"파일을 찾을 수 없습니다: {file_path}")

        ext = os.path.splitext(file_path)[1].lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"지원하지 않는 파일 형식입니다 ({ext}). TIF 또는 PDF 파일만 열 수 있습니다."
            )

        self.file_path = os.path.abspath(file_path)
        self.ext = ext
        self.source_type = "pdf" if ext == ".pdf" else "tif"
        self.pdf_dpi = max(72, min(400, int(pdf_dpi)))

        self._pdf_doc: Optional[pymupdf.Document] = None
        self._tif_page_count: int = 0
        self._page_cache: dict[int, LoadedPage] = {}

        if self.source_type == "pdf":
            self._pdf_doc = pymupdf.open(self.file_path)
            self.page_count = len(self._pdf_doc)
        else:
            # Allow large engineering drawings without PIL decompression bomb error
            Image.MAX_IMAGE_PIXELS = None
            with Image.open(self.file_path) as img:
                self._tif_page_count = getattr(img, "n_frames", 1)
            self.page_count = self._tif_page_count

        if self.page_count <= 0:
            raise ValueError("도면 파일에 페이지가 없습니다.")

    def close(self) -> None:
        if self._pdf_doc is not None:
            self._pdf_doc.close()
            self._pdf_doc = None
        self._page_cache.clear()

    def __enter__(self) -> "DrawingDocument":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def get_pdf_document(self) -> Optional[pymupdf.Document]:
        return self._pdf_doc

    def get_page(self, page_index: int) -> LoadedPage:
        if page_index < 0 or page_index >= self.page_count:
            raise IndexError(f"페이지 인덱스 범위 초과: {page_index} / {self.page_count}")

        if page_index in self._page_cache:
            return self._page_cache[page_index]

        if self.source_type == "pdf":
            loaded = self._load_pdf_page(page_index)
        else:
            loaded = self._load_tif_page(page_index)

        self._page_cache[page_index] = loaded
        return loaded

    def _load_pdf_page(self, page_index: int) -> LoadedPage:
        assert self._pdf_doc is not None
        page = self._pdf_doc[page_index]
        rect = page.rect  # Rotated visible CropBox in points

        # Cap rendered dimension so huge A0 drawings don't exhaust RAM
        max_side_px = 6500
        scale = self.pdf_dpi / 72.0
        est_max = max(rect.width, rect.height) * scale
        if est_max > max_side_px:
            scale = max_side_px / max(rect.width, rect.height)
        effective_dpi = scale * 72.0

        mat = pymupdf.Matrix(scale, scale)
        pix = page.get_pixmap(matrix=mat, alpha=False, colorspace=pymupdf.csRGB)
        img_rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        return LoadedPage(
            page_index=page_index,
            image_bgr=img_bgr,
            dpi_x=effective_dpi,
            dpi_y=effective_dpi,
            pdf_width_pt=float(rect.width),
            pdf_height_pt=float(rect.height),
            source_type="pdf",
        )

    def _load_tif_page(self, page_index: int) -> LoadedPage:
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(self.file_path) as img:
            img.seek(page_index)
            dpi_info = img.info.get("dpi", (200.0, 200.0))
            if isinstance(dpi_info, (tuple, list)) and len(dpi_info) >= 2:
                dpi_x = float(dpi_info[0]) if dpi_info[0] and dpi_info[0] > 10 else 200.0
                dpi_y = float(dpi_info[1]) if dpi_info[1] and dpi_info[1] > 10 else 200.0
            else:
                dpi_x = dpi_y = 200.0

            # Handle 1-bit monochrome, grayscale, RGBA, CMYK, 16-bit TIFFs cleanly
            if img.mode in ("I;16", "I;16B", "I;16L", "I"):
                arr = np.array(img, dtype=np.float32)
                max_val = float(arr.max()) if arr.size > 0 else 1.0
                if max_val > 0:
                    arr = (arr / max_val) * 255.0
                arr8 = np.clip(arr, 0, 255).astype(np.uint8)
                img_bgr = cv2.cvtColor(arr8, cv2.COLOR_GRAY2BGR)
            elif img.mode == "RGBA":
                bg = Image.new("RGB", img.size, (255, 255, 255))
                bg.paste(img, mask=img.split()[3])
                img_bgr = cv2.cvtColor(np.array(bg, dtype=np.uint8), cv2.COLOR_RGB2BGR)
            else:
                rgb = img.convert("RGB")
                img_bgr = cv2.cvtColor(np.array(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)

        h, w = img_bgr.shape[:2]
        pdf_w_pt = (w / dpi_x) * 72.0
        pdf_h_pt = (h / dpi_y) * 72.0

        return LoadedPage(
            page_index=page_index,
            image_bgr=img_bgr,
            dpi_x=dpi_x,
            dpi_y=dpi_y,
            pdf_width_pt=pdf_w_pt,
            pdf_height_pt=pdf_h_pt,
            source_type="tif",
        )
