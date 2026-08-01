"""
src/preprocessing.py — Stage 0: Image loading and preparation.

One input image, TWO prepared outputs:
  - "original"  : color image, untouched apart from resizing.
                  Face matching needs color + natural texture — aggressive
                  filtering destroys the cues ArcFace and liveness rely on.
  - "ocr_ready" : grayscale, contrast-boosted, denoised, (gently) deskewed.
                  OCR wants clean high-contrast text and does not care
                  about color.

This split is the reason preprocessing is its own module.
"""

import logging

import cv2
import numpy as np

import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_image(source) -> np.ndarray:
    """
    Load an image into a BGR numpy array.

    Accepts either a filesystem path (str) or raw bytes (what Streamlit's
    file_uploader gives us). Raises ValueError with a human-readable message
    on anything unusable — the verifier converts these into report reasons.
    """
    if isinstance(source, (bytes, bytearray)):
        buffer = np.frombuffer(source, dtype=np.uint8)
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    elif isinstance(source, str):
        image = cv2.imread(source, cv2.IMREAD_COLOR)
    else:
        raise ValueError(f"Unsupported image source type: {type(source)}")

    if image is None:
        raise ValueError("File could not be decoded as an image (corrupt or wrong format)")

    height, width = image.shape[:2]
    if min(height, width) < config.MIN_IMAGE_DIMENSION:
        raise ValueError(
            f"Image too small ({width}x{height}); minimum dimension is "
            f"{config.MIN_IMAGE_DIMENSION}px — OCR and face detection would be unreliable"
        )
    return image


def resize_if_needed(image: np.ndarray) -> np.ndarray:
    """
    Downscale very large images so OCR and face detection run in reasonable
    time. Aspect ratio preserved; we never UPSCALE (interpolation invents
    pixels and fabricated detail helps nothing downstream).
    """
    height, width = image.shape[:2]
    largest = max(height, width)
    if largest <= config.MAX_IMAGE_DIMENSION:
        return image

    scale = config.MAX_IMAGE_DIMENSION / largest
    new_size = (int(width * scale), int(height * scale))
    logger.info("Downscaling image from %sx%s to %sx%s", width, height, *new_size)
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# OCR preparation
# ---------------------------------------------------------------------------
def prepare_for_ocr(image: np.ndarray) -> np.ndarray:
    """
    Produce the OCR-friendly variant:

      1. Grayscale      — text is luminance information.
      2. CLAHE          — local contrast boost; rescues washed-out or
                          unevenly lit card photos without blowing out
                          well-lit ones (unlike global histogram EQ).
      3. Mild denoise   — fastNlMeansDenoising with a LOW strength: phone
                          photos carry sensor noise, but over-denoising
                          erases thin strokes of small ID fonts.
      4. Deskew (gentle)— only if we confidently detect a small rotation.

    Deliberately NOT binarizing/thresholding: PaddleOCR's detector is
    trained on natural images and often performs WORSE on hard-binarized
    input. (Good interview nugget — "more preprocessing" is not always
    better; know what your downstream model expects.)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrasted = clahe.apply(gray)

    denoised = cv2.fastNlMeansDenoising(contrasted, h=7)

    return _deskew_if_confident(denoised)


def _deskew_if_confident(gray: np.ndarray, max_correction_deg: float = 10.0) -> np.ndarray:
    """
    Conservative deskew. Estimate the dominant text angle from the minimum
    area rectangle around strong edges; correct ONLY if the angle is small
    but non-trivial (0.5°–10°).

    Why so cautious: a wrong deskew is worse than none, and busy card
    backgrounds can fool angle estimation. Outside our confidence window we
    return the image untouched.
    """
    edges = cv2.Canny(gray, 50, 150)
    coordinates = np.column_stack(np.where(edges > 0))
    if len(coordinates) < 100:          # not enough structure to estimate anything
        return gray

    angle = cv2.minAreaRect(coordinates)[-1]
    # minAreaRect returns angles in [-90, 0); map to a signed skew
    if angle < -45:
        angle = angle + 90

    if not (0.5 <= abs(angle) <= max_correction_deg):
        return gray                     # either already straight, or too wild to trust

    height, width = gray.shape[:2]
    rotation = cv2.getRotationMatrix2D((width // 2, height // 2), angle, 1.0)
    logger.info("Deskewing by %.2f degrees", angle)
    return cv2.warpAffine(
        gray, rotation, (width, height),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE,
    )


# ---------------------------------------------------------------------------
# Entry point used by verifier.py
# ---------------------------------------------------------------------------
def preprocess(source) -> dict:
    """
    Full Stage-0 pipeline. Returns:
        {"original": BGR color image, "ocr_ready": processed grayscale image}
    Raises ValueError for unusable inputs (caught upstream by the verifier).
    """
    image = load_image(source)
    image = resize_if_needed(image)
    return {
        "original": image,
        "ocr_ready": prepare_for_ocr(image),
    }