"""PDF native text extraction, image rendering, quality checking, OCR, and CER computation."""
from __future__ import annotations

import io
import re
import unicodedata
from pathlib import Path
from typing import Any, Optional

import fitz  # PyMuPDF
import numpy as np
from PIL import Image

from config.settings import BASE_DIR, LOGS_DIR


_EASYOCR_READERS: dict[tuple[str, ...], Any] = {}
_RAPIDOCR_ENGINE: Any = None


class ExtractionError(RuntimeError):
    """Structured error raised when PDF extraction or OCR fails."""

    def __init__(self, message: str, diagnostic: dict[str, Any]):
        super().__init__(message)
        self.diagnostic = diagnostic


def _get_easyocr_reader(langs: tuple[str, ...]):
    if langs not in _EASYOCR_READERS:
        import easyocr

        _EASYOCR_READERS[langs] = easyocr.Reader(list(langs), gpu=False, verbose=False)
    return _EASYOCR_READERS[langs]


def _get_rapidocr_engine():
    global _RAPIDOCR_ENGINE
    if _RAPIDOCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _RAPIDOCR_ENGINE = RapidOCR()
    return _RAPIDOCR_ENGINE


def render_pdf_page_image(pdf_path: str | Path, page_number_1based: int, dpi: int = 220) -> Image.Image:
    """Render a single 1-based physical PDF page to a PIL RGB Image."""
    path = Path(pdf_path)
    if not path.is_absolute():
        path = BASE_DIR / path
    if not path.exists():
        raise ExtractionError(
            f"PDF file not found: {path}",
            {"step": "render_pdf_page_image", "path": str(path), "page": page_number_1based, "reason": "file_not_found"},
        )
    try:
        doc = fitz.open(str(path))
    except Exception as exc:
        raise ExtractionError(
            f"Failed to open PDF '{path.name}': {exc}",
            {"step": "open_pdf", "path": str(path), "error_type": type(exc).__name__, "error": str(exc)},
        ) from exc

    try:
        if page_number_1based < 1 or page_number_1based > len(doc):
            raise ExtractionError(
                f"Page {page_number_1based} out of range for '{path.name}' (1..{len(doc)}).",
                {"step": "page_bounds", "path": str(path), "page": page_number_1based, "num_pages": len(doc)},
            )
        page = doc[page_number_1based - 1]
        zoom = dpi / 72.0
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        return img
    finally:
        doc.close()


def extract_native_pdf_page(pdf_path: str | Path, page_number_1based: int) -> dict[str, Any]:
    """Extract selectable text from a single 1-based physical PDF page using PyMuPDF (+pdfplumber fallback)."""
    path = Path(pdf_path)
    if not path.is_absolute():
        path = BASE_DIR / path
    if not path.exists():
        raise ExtractionError(
            f"PDF file not found: {path}",
            {"step": "extract_native_pdf_page", "path": str(path), "page": page_number_1based, "reason": "file_not_found"},
        )
    try:
        doc = fitz.open(str(path))
    except Exception as exc:
        raise ExtractionError(
            f"Unreadable or corrupt PDF '{path.name}': {exc}",
            {"step": "fitz_open", "path": str(path), "error_type": type(exc).__name__, "error": str(exc)},
        ) from exc

    try:
        if page_number_1based < 1 or page_number_1based > len(doc):
            raise ExtractionError(
                f"Page {page_number_1based} out of range for '{path.name}' (total {len(doc)}).",
                {"step": "page_bounds", "path": str(path), "page": page_number_1based, "num_pages": len(doc)},
            )
        page = doc[page_number_1based - 1]
        text = page.get_text("text") or ""
        num_images = len(page.get_images(full=False))
        num_pages = len(doc)
    finally:
        doc.close()

    extractor = "pymupdf"
    if not text.strip():
        try:
            import pdfplumber

            with pdfplumber.open(str(path)) as pdf:
                p_text = pdf.pages[page_number_1based - 1].extract_text() or ""
                if p_text.strip():
                    text = p_text
                    extractor = "pdfplumber"
        except Exception:
            pass

    return {
        "text": text,
        "extractor": extractor,
        "num_images": num_images,
        "num_pages": num_pages,
        "has_selectable_text": bool(text.strip()),
    }


def assess_extraction_quality(text: str, language: str = "en") -> dict[str, Any]:
    """Detect empty, image-only, or encoding-corrupted PDF text layers."""
    stripped = text.strip()
    if len(stripped) < 20:
        return {
            "quality_ok": False,
            "page_type": "image_only_or_empty",
            "reason": "Selectable text is empty or below minimum character threshold.",
        }

    if "\ufffd" in stripped:
        return {
            "quality_ok": False,
            "page_type": "corrupted_encoding",
            "reason": "Unicode replacement character (U+FFFD) found in native text.",
        }

    if language == "hi":
        # Check for broken legacy Devanagari font mapping seen in IndiaCode Hindi PDFs
        # e.g. 'ककसी', 'अविवियम', 'संसूचिा', 'प्रवतग्रहर्', space before combining matra
        broken_patterns = [
            r"कक",
            r"अविवियम",
            r"संसूचिा",
            r"प्रवतग्रहर्",
            r"विवि",
            r"स्\s+था",
            r"व्\s+य",
            r"\s+[\u093e-\u094d\u0902]",
        ]
        hits = sum(len(re.findall(pat, stripped)) for pat in broken_patterns)
        devanagari_chars = len(re.findall(r"[\u0900-\u097F]", stripped))
        if devanagari_chars < 15 or hits >= 3:
            return {
                "quality_ok": False,
                "page_type": "corrupted_hindi_font_layer",
                "reason": (
                    f"Detected {hits} broken Devanagari glyph/matra sequences "
                    f"(e.g., mangled 'नि'/'धि'/'कि' glyphs in native PDF text layer); OCR required."
                ),
            }

    return {
        "quality_ok": True,
        "page_type": "native_text",
        "reason": "Native selectable text passed quality checks.",
    }


def run_ocr_on_image(
    image: Image.Image,
    language: str = "en",
    preferred_engine: str = "easyocr",
) -> dict[str, Any]:
    """Run OCR on a rendered PIL image with documented CPU fallbacks."""
    img_np = np.array(image)
    errors: list[dict[str, str]] = []

    if preferred_engine == "rapidocr" and language == "en":
        try:
            engine = _get_rapidocr_engine()
            result, _ = engine(img_np)
            lines = [row[1] for row in (result or []) if len(row) >= 2]
            return {"text": "\n".join(lines), "engine": "rapidocr_onnxruntime", "fallback_used": False, "errors": []}
        except Exception as exc:
            errors.append({"engine": "rapidocr_onnxruntime", "error": str(exc)})

    if preferred_engine in ("easyocr", "auto", "rapidocr"):
        try:
            langs = ("hi", "en") if language == "hi" else ("en",)
            reader = _get_easyocr_reader(langs)
            # Group detections into visual lines using y-coordinate clustering
            results = reader.readtext(img_np, detail=1, paragraph=False)
            text = _assemble_easyocr_lines(results)
            return {
                "text": text,
                "engine": f"easyocr_{'+'.join(langs)}",
                "fallback_used": preferred_engine != "easyocr",
                "errors": errors,
            }
        except Exception as exc:
            errors.append({"engine": "easyocr", "error": str(exc)})

    # Fallback 1: RapidOCR (ONNX)
    if language == "en":
        try:
            engine = _get_rapidocr_engine()
            result, _ = engine(img_np)
            lines = [row[1] for row in (result or []) if len(row) >= 2]
            return {"text": "\n".join(lines), "engine": "rapidocr_onnxruntime", "fallback_used": True, "errors": errors}
        except Exception as exc:
            errors.append({"engine": "rapidocr_onnxruntime", "error": str(exc)})

    # Fallback 2: Tesseract
    try:
        import pytesseract

        tess_lang = "hin+eng" if language == "hi" else "eng"
        text = pytesseract.image_to_string(image, lang=tess_lang)
        return {"text": text, "engine": f"tesseract_{tess_lang}", "fallback_used": True, "errors": errors}
    except Exception as exc:
        errors.append({"engine": "pytesseract", "error": str(exc)})

    raise ExtractionError(
        "All OCR engines failed.",
        {"step": "run_ocr_on_image", "language": language, "errors": errors},
    )


def _assemble_easyocr_lines(detections: list[Any]) -> str:
    """Sort EasyOCR bounding boxes top-to-bottom, left-to-right into clean lines."""
    if not detections:
        return ""
    items = []
    for bbox, txt, conf in detections:
        ys = [pt[1] for pt in bbox]
        xs = [pt[0] for pt in bbox]
        y_center = sum(ys) / 4.0
        height = max(ys) - min(ys)
        x_left = min(xs)
        items.append((y_center, x_left, height, txt))

    items.sort(key=lambda x: (x[0], x[1]))
    lines: list[list[tuple[float, str]]] = []
    line_ys: list[float] = []
    avg_h = max(10.0, float(np.median([it[2] for it in items])))
    tol = avg_h * 0.55

    for yc, xl, h, txt in items:
        placed = False
        for i, ly in enumerate(line_ys):
            if abs(yc - ly) <= tol:
                lines[i].append((xl, txt))
                line_ys[i] = (line_ys[i] + yc) / 2.0
                placed = True
                break
        if not placed:
            lines.append([(xl, txt)])
            line_ys.append(yc)

    out_lines = []
    for ln in lines:
        ln.sort(key=lambda p: p[0])
        out_lines.append(" ".join(t for _, t in ln))
    return "\n".join(out_lines)


def extract_pdf_page_smart(
    pdf_path: str | Path,
    page_number_1based: int,
    language: str = "en",
    force_mode: Optional[str] = None,
    preferred_ocr_engine: str = "easyocr",
) -> dict[str, Any]:
    """
    Extract text from one 1-based physical PDF page.
    Automatically detects image-only or encoding-corrupted pages and falls back to OCR.
    Preserves original extracted text and records diagnostics.
    """
    native = extract_native_pdf_page(pdf_path, page_number_1based)
    quality = assess_extraction_quality(native["text"], language=language)

    used_mode = "native"
    final_text = native["text"]
    ocr_meta: dict[str, Any] = {}

    if force_mode == "ocr" or (force_mode != "native" and not quality["quality_ok"]):
        img = render_pdf_page_image(pdf_path, page_number_1based, dpi=220)
        ocr_res = run_ocr_on_image(img, language=language, preferred_engine=preferred_ocr_engine)
        final_text = ocr_res["text"]
        used_mode = "ocr"
        ocr_meta = {"ocr_engine": ocr_res["engine"], "ocr_errors": ocr_res["errors"]}

    # Post-extraction preservation checks (negations, monetary amounts, Hindi Unicode)
    negation_tokens = re.findall(r"\bnot\b|\bNOT\b|नहीं", final_text)
    amount_tokens = re.findall(r"(?:INR|Rs\.?)\s*[\d,]+(?:\.\d+)?|[\d,]+\s*रुपये", final_text)

    return {
        "file_path": str(pdf_path),
        "page": page_number_1based,
        "language": language,
        "mode_used": used_mode,
        "native_extractor": native["extractor"],
        "native_text": native["text"],
        "native_quality": quality,
        "text": final_text,
        "num_pages": native["num_pages"],
        "num_images": native["num_images"],
        "preserved_negations": negation_tokens,
        "preserved_amounts": amount_tokens,
        **ocr_meta,
    }


def levenshtein_distance(a: str, b: str) -> int:
    """Standard dynamic-programming Levenshtein character edit distance."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if len(b) == 0:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def normalize_ocr_text(text: str) -> str:
    """Unicode NFC + collapsed whitespace normalization applied identically to pred & ref."""
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", text).strip()


def compute_cer(prediction: str, reference: str, normalize_whitespace: bool = False) -> dict[str, Any]:
    """Compute Character Error Rate = Edit Distance / Reference Character Count."""
    pred_s = normalize_ocr_text(prediction) if normalize_whitespace else unicodedata.normalize("NFC", prediction)
    ref_s = normalize_ocr_text(reference) if normalize_whitespace else unicodedata.normalize("NFC", reference)
    dist = levenshtein_distance(pred_s, ref_s)
    ref_len = max(1, len(ref_s))
    return {
        "edit_distance": dist,
        "reference_char_count": len(ref_s),
        "prediction_char_count": len(pred_s),
        "cer": round(dist / ref_len, 6),
        "normalized": normalize_whitespace,
    }
