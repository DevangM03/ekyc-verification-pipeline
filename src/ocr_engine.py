"""
src/ocr_engine.py — Stage 1: Text extraction via PaddleOCR.

A deliberately THIN wrapper. Its only jobs:
  1. Load the PaddleOCR model exactly once (lazy singleton) — the first
     call downloads pretrained weights, every later call reuses them.
  2. Accept our preprocessed grayscale image and hand PaddleOCR the
     3-channel input it expects.
  3. Return clean, confidence-filtered results in OUR shape, so the parser
     never needs to know PaddleOCR's raw output format.

No parsing logic lives here. If you find yourself writing a regex in this
file, you are in the wrong file — that belongs in field_parser.py.

NOTE: written against the PaddleOCR 2.x API. Pin `paddleocr==2.7.3` in
requirements.txt — the 3.x line changed both the call signature and the
result structure, and tonight is not the night to chase that.
"""

import logging

import cv2
import numpy as np

import config

logger = logging.getLogger(__name__)

# Module-level singleton — populated on first use.
_OCR_MODEL = None


def _get_model():
    """
    Lazy-load PaddleOCR once per process.

    Import happens inside the function (not at module top) so that simply
    importing our package never triggers a multi-second model load — only
    actually *using* OCR does. First run downloads detector + recognizer
    weights to ~/.paddleocr and caches them on disk.
    """
    global _OCR_MODEL
    if _OCR_MODEL is None:
        from paddleocr import PaddleOCR  # deferred import, see docstring

        logger.info("Loading PaddleOCR model (first call only)...")
        _OCR_MODEL = PaddleOCR(
            use_angle_cls=True,        # handles text printed upside-down/rotated 90°
            lang=config.OCR_LANG,
            show_log=False,            # Paddle is very chatty otherwise
        )
    return _OCR_MODEL


def extract_text(image: np.ndarray) -> dict:
    """
    Run OCR on a preprocessed image.

    Input : grayscale (2D) or color (3D) numpy array — grayscale is
            converted to 3-channel because Paddle's detector expects it.
    Output: {
        "lines": [ {"text": str, "confidence": float, "box": [[x,y]x4]} ],
        "full_text": str,       # all kept lines joined with newlines
        "dropped": int,         # lines discarded below the confidence floor
    }

    Lines under config.OCR_CONFIDENCE_THRESHOLD are dropped HERE, before
    the parser ever sees them: garbage text creates false regex matches
    (a misread digit string can look exactly like an ID number).
    """
    if image is None:
        raise ValueError("extract_text received None instead of an image")

    if image.ndim == 2:                             # grayscale -> 3-channel
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    model = _get_model()
    raw = model.ocr(image, cls=True)

    lines, dropped = [], 0

    # PaddleOCR returns a list per input image; raw[0] is our page.
    # It is [None] or [] when nothing was detected (blank/blurred input).
    page = raw[0] if raw else None
    if page:
        for detection in page:
            box, (text, confidence) = detection[0], detection[1]
            if confidence < config.OCR_CONFIDENCE_THRESHOLD:
                dropped += 1
                continue
            lines.append({
                "text": text.strip(),
                "confidence": float(confidence),
                "box": box,
            })

    logger.info("OCR: kept %d lines, dropped %d below confidence %.2f",
                len(lines), dropped, config.OCR_CONFIDENCE_THRESHOLD)

    return {
        "lines": lines,
        "full_text": "\n".join(line["text"] for line in lines),
        "dropped": dropped,
    }