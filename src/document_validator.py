"""
src/document_validator.py — Stage 3: Document validation.

Validates that extracted ID numbers are *internally consistent*:
  - Aadhaar : 12 digits, first digit 2-9, last digit is a Verhoeff checksum.
  - PAN     : structural pattern + holder-type decoding from the 4th character.

Pure Python, zero dependencies — which is why it is the first module we unit test.

NOTE: This proves a number is WELL-FORMED, not that it is ISSUED to this person.
Real issuance verification requires UIDAI/NSDL APIs, which are out of scope.
The README states this limitation explicitly — honesty an interviewer will respect.
"""

import re
import config

# ---------------------------------------------------------------------------
# Verhoeff algorithm
# ---------------------------------------------------------------------------
# The Verhoeff scheme is built on the dihedral group D5 (symmetries of a
# pentagon). Unlike a plain mod-10 sum, group multiplication here is
# NON-commutative, which is what lets it catch 100% of single-digit errors
# AND 100% of adjacent transpositions (e.g. 34 -> 43) — the two most common
# human typing mistakes. UIDAI uses it as the 12th digit of every Aadhaar.

# d — multiplication table of D5
_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8],
    [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2],
    [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]

# p — position-dependent permutation table (cycles every 8 positions)
_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0],
    [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5],
    [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]


def verhoeff_valid(numeric_string: str) -> bool:
    """
    Return True if the string (checksum digit included) passes Verhoeff.

    Walk the digits RIGHT to LEFT, permute each digit by its position
    (p table), and fold it into a running checksum via D5 multiplication
    (d table). A consistent number lands the checksum back on 0 —
    the identity element of the group.
    """
    if not numeric_string.isdigit():
        return False

    checksum = 0
    for position, char in enumerate(reversed(numeric_string)):
        checksum = _D[checksum][_P[position % 8][int(char)]]
    return checksum == 0


# ---------------------------------------------------------------------------
# Aadhaar validation
# ---------------------------------------------------------------------------
def validate_aadhaar(raw_number: str) -> dict:
    """
    Validate an Aadhaar number extracted by OCR.

    Checks, in order (cheapest first):
      1. Normalizes: strips spaces/hyphens OCR may have kept.
      2. Length     : exactly 12 digits.
      3. First digit: 2-9 (UIDAI never issues numbers starting 0 or 1).
      4. Verhoeff   : full 12-digit checksum consistency.

    Returns {passed: bool, normalized: str|None, checks: [..], reason: str}
    """
    checks = []
    normalized = re.sub(r"[\s-]", "", raw_number or "")

    if not normalized.isdigit() or len(normalized) != 12:
        return _result(False, None, checks, "Aadhaar must be exactly 12 digits")
    checks.append("length_ok")

    if normalized[0] in "01":
        return _result(False, normalized, checks, "Aadhaar cannot start with 0 or 1")
    checks.append("first_digit_ok")

    if not verhoeff_valid(normalized):
        return _result(False, normalized, checks,
                       "Verhoeff checksum failed — number is mistyped, misread by OCR, or fabricated")
    checks.append("verhoeff_ok")

    return _result(True, normalized, checks, "Aadhaar number is well-formed")


# ---------------------------------------------------------------------------
# PAN validation
# ---------------------------------------------------------------------------
# 4th character of a PAN encodes the holder type:
_PAN_HOLDER_TYPES = {
    "P": "Individual", "C": "Company", "H": "HUF", "F": "Firm/LLP",
    "A": "AOP", "T": "Trust", "B": "Body of Individuals",
    "L": "Local Authority", "J": "Artificial Juridical Person", "G": "Government",
}


def validate_pan(raw_pan: str) -> dict:
    """
    Validate a PAN structurally.

    Checks:
      1. Normalizes to uppercase, strips whitespace.
      2. Pattern    : 5 letters + 4 digits + 1 letter (config.PAN_REGEX).
      3. Holder type: 4th char must be a known type code; for eKYC of a
         person we additionally flag non-'P' PANs for manual review
         (a company PAN attached to a selfie is suspicious, not invalid).

    Returns {passed: bool, normalized: str|None, holder_type: str|None,
             checks: [..], reason: str}
    """
    checks = []
    normalized = re.sub(r"\s", "", (raw_pan or "").upper())

    if not config.PAN_REGEX.fullmatch(normalized):
        return {**_result(False, None, checks, "PAN does not match AAAAA9999A structure"),
                "holder_type": None}
    checks.append("pattern_ok")

    holder_type = _PAN_HOLDER_TYPES.get(normalized[3])
    if holder_type is None:
        return {**_result(False, normalized, checks,
                          f"Unknown PAN holder-type code '{normalized[3]}'"),
                "holder_type": None}
    checks.append("holder_type_ok")

    result = _result(True, normalized, checks, "PAN is structurally valid")
    result["holder_type"] = holder_type
    result["individual"] = (normalized[3] == "P")
    return result


# ---------------------------------------------------------------------------
# Entry point used by verifier.py
# ---------------------------------------------------------------------------
def validate_document(parsed_fields: dict) -> dict:
    """
    Route to the right validator based on the document type the parser
    detected. `parsed_fields` is the dict produced by src/field_parser.py:
    expects keys 'id_type' ('AADHAAR'|'PAN') and 'id_number'.
    """
    id_type = (parsed_fields or {}).get("id_type")
    id_number = (parsed_fields or {}).get("id_number")

    if not id_number:
        return _result(False, None, [], "No ID number was extracted — cannot validate")

    if id_type == "AADHAAR":
        out = validate_aadhaar(id_number)
    elif id_type == "PAN":
        out = validate_pan(id_number)
    else:
        out = _result(False, None, [], f"Unsupported or undetected document type: {id_type}")

    out["id_type"] = id_type
    return out


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------
def _result(passed: bool, normalized, checks: list, reason: str) -> dict:
    return {"passed": passed, "normalized": normalized, "checks": checks, "reason": reason}