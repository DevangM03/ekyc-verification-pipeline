"""
src/field_parser.py — Stage 2: Turn raw OCR lines into structured fields.

Input : the dict produced by ocr_engine.extract_text()
Output: {
    "id_type":  "AADHAAR" | "PAN" | None,
    "id_number": str | None,
    "name":      str | None,
    "dob":       str | None,        # DD/MM/YYYY as printed
    "gender":    str | None,        # Aadhaar only; PAN does not print it
    "field_confidence": {field: float},   # OCR confidence of the source line
    "warnings":  [str],             # everything we were unsure about
}

Design principle: NO ML here — pure regex + positional heuristics. Indian ID
cards have semi-fixed layouts, and exploiting that structure is more reliable
(and more explainable) than throwing an NER model at 6 lines of text.
Every extracted field records the confidence of the OCR line it came from,
so downstream stages know how much to trust each value.
"""

import logging

import config

logger = logging.getLogger(__name__)

# Lines that can never be a person's name — label text and boilerplate that
# appears on the cards themselves. Lowercase, substring-matched.
_NAME_BLACKLIST = [
    "government of india", "govt. of india", "govt of india",
    "unique identification", "uidai", "aadhaar",
    "income tax department", "permanent account number",
    "date of birth", "year of birth", "dob",
    "male", "female", "signature", "father", "name",
    "india", "authority", "account number card",
]


# ---------------------------------------------------------------------------
# Document type detection
# ---------------------------------------------------------------------------
def detect_document_type(full_text: str) -> str | None:
    """
    Score-based detection instead of first-keyword-wins.

    Evidence for each type = keyword hits (1 point each) + a regex match for
    that type's ID number (2 points — a structurally valid ID number is
    stronger evidence than a word, since OCR mangles words more often than
    digit blocks). Highest score wins; tie or zero -> None (unknown).
    """
    text = full_text.lower()

    aadhaar_score = sum(1 for kw in config.AADHAAR_KEYWORDS if kw in text)
    pan_score = sum(1 for kw in config.PAN_KEYWORDS if kw in text)

    if config.AADHAAR_REGEX.search(full_text):
        aadhaar_score += 2
    if config.PAN_REGEX.search(full_text.upper()):
        pan_score += 2

    if aadhaar_score == pan_score:
        return None
    return "AADHAAR" if aadhaar_score > pan_score else "PAN"


# ---------------------------------------------------------------------------
# Per-field extractors
# ---------------------------------------------------------------------------
def _find_in_lines(lines: list, regex, transform=None):
    """
    Search line-by-line (not the joined blob) so we keep the OCR confidence
    and index of the exact line a match came from. Returns
    (matched_string, line_confidence, line_index) or (None, None, None).
    """
    for index, line in enumerate(lines):
        text = transform(line["text"]) if transform else line["text"]
        match = regex.search(text)
        if match:
            return match.group(0), line["confidence"], index
    return None, None, None


def _extract_id_number(lines: list, id_type: str):
    if id_type == "AADHAAR":
        return _find_in_lines(lines, config.AADHAAR_REGEX)
    if id_type == "PAN":
        return _find_in_lines(lines, config.PAN_REGEX, transform=str.upper)
    return None, None, None


def _extract_dob(lines: list):
    """DD/MM/YYYY or DD-MM-YYYY. Aadhaar sometimes prints only
    'Year of Birth: YYYY' — we degrade to that with a warning."""
    value, confidence, index = _find_in_lines(lines, config.DOB_REGEX)
    if value:
        return value, confidence, index, None

    import re
    yob = re.compile(r"(?:year of birth|yob)\s*[:\-]?\s*(\d{4})", re.IGNORECASE)
    for index, line in enumerate(lines):
        match = yob.search(line["text"])
        if match:
            return match.group(1), line["confidence"], index, \
                "Only Year of Birth printed on card — full DOB unavailable"
    return None, None, None, None


def _extract_gender(lines: list):
    """Aadhaar prints MALE/FEMALE; PAN prints nothing. Word-boundary check
    so 'FEMALE' is not double-counted as containing 'MALE'."""
    import re
    for index, line in enumerate(lines):
        text = line["text"].lower()
        if re.search(r"\bfemale\b", text):
            return "FEMALE", line["confidence"], index
        if re.search(r"\bmale\b", text):
            return "MALE", line["confidence"], index
    return None, None, None


def _extract_name(lines: list, id_type: str, dob_index):
    """
    The hardest field — neither card labels the name in a machine-friendly
    way, so we use POSITION:

      Aadhaar: the English name is printed directly ABOVE the DOB line.
               So: walk upward from the DOB line and take the first
               plausible candidate.
      PAN    : name is the first plausible candidate line from the top
               (newer cards put it right under the header block).

    'Plausible candidate' = alphabetic-dominant, not in the blacklist,
    not an ID number or date, at least 3 characters.
    """
    def plausible(text: str) -> bool:
        lowered = text.lower().strip()
        if len(lowered) < 3:
            return False
        if any(term in lowered for term in _NAME_BLACKLIST):
            return False
        if config.AADHAAR_REGEX.search(text) or config.PAN_REGEX.search(text.upper()):
            return False
        if config.DOB_REGEX.search(text):
            return False
        letters = sum(char.isalpha() or char.isspace() for char in text)
        return letters / max(len(text), 1) > 0.8      # mostly letters

    if id_type == "AADHAAR" and dob_index is not None:
        for index in range(dob_index - 1, -1, -1):     # walk upward from DOB
            if plausible(lines[index]["text"]):
                return lines[index]["text"].title(), lines[index]["confidence"], index

    # PAN, or Aadhaar without a DOB anchor: first plausible line top-down
    for index, line in enumerate(lines):
        if plausible(line["text"]):
            return line["text"].title(), line["confidence"], index

    return None, None, None


# ---------------------------------------------------------------------------
# Entry point used by verifier.py
# ---------------------------------------------------------------------------
def parse_fields(ocr_output: dict) -> dict:
    """Full Stage-2 pipeline: detect type, then extract each field."""
    lines = ocr_output.get("lines", [])
    full_text = ocr_output.get("full_text", "")
    warnings = []

    if not lines:
        return {"id_type": None, "id_number": None, "name": None, "dob": None,
                "gender": None, "field_confidence": {},
                "warnings": ["OCR returned no usable text — image may be blank, blurred, or glared"]}

    id_type = detect_document_type(full_text)
    if id_type is None:
        warnings.append("Could not confidently detect document type (Aadhaar vs PAN)")

    id_number, id_conf, _ = _extract_id_number(lines, id_type)
    if id_type and not id_number:
        warnings.append(f"Detected {id_type} but could not extract its ID number")

    dob, dob_conf, dob_index, dob_warning = _extract_dob(lines)
    if dob_warning:
        warnings.append(dob_warning)

    gender, gender_conf, _ = _extract_gender(lines)
    if id_type == "AADHAAR" and gender is None:
        warnings.append("Gender not found (expected on Aadhaar)")

    name, name_conf, _ = _extract_name(lines, id_type, dob_index)
    if name is None:
        warnings.append("Name could not be extracted — positional heuristics found no candidate")

    field_confidence = {
        field: conf for field, conf in
        [("id_number", id_conf), ("dob", dob_conf),
         ("gender", gender_conf), ("name", name_conf)]
        if conf is not None
    }

    logger.info("Parsed %s | fields found: %s | warnings: %d",
                id_type, list(field_confidence.keys()), len(warnings))

    return {"id_type": id_type, "id_number": id_number, "name": name,
            "dob": dob, "gender": gender,
            "field_confidence": field_confidence, "warnings": warnings}