"""
config.py — Central configuration for the eKYC Verification Pipeline.

Every tunable value in the project lives here and nowhere else.
Each threshold has a comment explaining WHY it is set where it is,
because these are exactly the numbers an interviewer will probe.
"""

import os
import re

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLES_DIR = os.path.join(BASE_DIR, "samples")
SAMPLE_IDS_DIR = os.path.join(SAMPLES_DIR, "ids")
SAMPLE_SELFIES_DIR = os.path.join(SAMPLES_DIR, "selfies")

# ---------------------------------------------------------------------------
# Image constraints (checked in utils/helpers.py before anything runs)
# ---------------------------------------------------------------------------
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_IMAGE_SIZE_MB = 10          # reject absurdly large uploads
MAX_IMAGE_DIMENSION = 2000      # px; larger images are downscaled to speed up OCR
MIN_IMAGE_DIMENSION = 200       # px; smaller than this and OCR/face detection are hopeless

# ---------------------------------------------------------------------------
# OCR settings (used by src/ocr_engine.py)
# ---------------------------------------------------------------------------
OCR_LANG = "en"                 # PaddleOCR language pack; English covers Aadhaar/PAN latin text
OCR_CONFIDENCE_THRESHOLD = 0.60
# Text lines below this confidence are discarded before parsing.
# 0.60 keeps slightly-blurry-but-usable lines while dropping garbage.
# Raising it improves precision of parsed fields but risks losing the ID number entirely.

# ---------------------------------------------------------------------------
# Document parsing patterns (used by src/field_parser.py)
# ---------------------------------------------------------------------------
# Aadhaar: 12 digits, first digit 2-9 (0 and 1 are reserved, never issued),
# usually printed in groups of 4 separated by spaces.
AADHAAR_REGEX = re.compile(r"\b[2-9]\d{3}\s?\d{4}\s?\d{4}\b")

# PAN: exactly 5 uppercase letters + 4 digits + 1 uppercase letter.
# 4th character encodes holder type ('P' = person) — validated separately.
PAN_REGEX = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")

# Date of birth: DD/MM/YYYY or DD-MM-YYYY as printed on both card types.
DOB_REGEX = re.compile(r"\b(\d{2})[/-](\d{2})[/-](\d{4})\b")

# Keywords used to auto-detect which document type we are looking at.
AADHAAR_KEYWORDS = ["aadhaar", "uidai", "unique identification", "govt. of india", "government of india"]
PAN_KEYWORDS = ["income tax", "permanent account number", "pan"]

# ---------------------------------------------------------------------------
# Face matching settings (used by src/face_matcher.py)
# ---------------------------------------------------------------------------
FACE_MODEL = "ArcFace"          # angular-margin embeddings; better separation than FaceNet
DETECTOR_BACKEND = "retinaface" # best at finding the small, low-res photo printed on ID cards
DETECTOR_FALLBACK = "opencv"    # fast fallback if retinaface fails to load
DISTANCE_METRIC = "cosine"

# DeepFace returns cosine DISTANCE (1 - similarity): LOWER = more similar.
# DeepFace's benchmarked threshold for ArcFace+cosine is 0.68.
# We tighten to 0.60 because in eKYC a false ACCEPT is fraud (catastrophic)
# while a false REJECT is friction (user retries) — so we bias strict.
FACE_DISTANCE_THRESHOLD = 0.60

# Between "clear match" and "clear reject" we route to a human instead of guessing.
# Distances in [THRESHOLD, MANUAL_REVIEW_BAND] → verdict MANUAL_REVIEW.
FACE_MANUAL_REVIEW_BAND = 0.68

# ---------------------------------------------------------------------------
# Liveness settings (used by src/liveness_detector.py)
# ---------------------------------------------------------------------------
LIVENESS_ENABLED = False         # flip to False to amputate the module cleanly
LIVENESS_THRESHOLD = 0.70       # min "real face" score to pass; below → spoof suspected

# ---------------------------------------------------------------------------
# Verdicts (used by src/verifier.py and app.py)
# ---------------------------------------------------------------------------
VERDICT_VERIFIED = "VERIFIED"
VERDICT_REJECTED = "REJECTED"
VERDICT_MANUAL_REVIEW = "MANUAL_REVIEW"

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s | %(name)s | %(levelname)s | %(message)s"