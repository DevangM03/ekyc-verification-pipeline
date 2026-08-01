"""
tests/test_validator.py — Unit tests for src/document_validator.py.

Pure-logic module, so tests run in milliseconds with zero model downloads.
Run from the repo root:  pytest tests/ -v

The two "known Verhoeff-valid" numbers below were verified empirically:
234123412346 (constructed) and 397788000234 — the number printed on
UIDAI's own specimen card, which turned out to carry a real checksum.
"""

import pytest

from src.document_validator import (
    verhoeff_valid,
    validate_aadhaar,
    validate_pan,
    validate_document,
)


# ---------------------------------------------------------------------------
# Verhoeff algorithm
# ---------------------------------------------------------------------------
class TestVerhoeff:
    def test_known_valid_numbers(self):
        assert verhoeff_valid("234123412346")
        assert verhoeff_valid("397788000234")   # UIDAI specimen card number

    def test_single_digit_error_is_caught(self):
        # Flip the last digit of a valid number -> must fail
        assert not verhoeff_valid("397788000235")
        # Flip a middle digit -> must fail
        assert not verhoeff_valid("397788100234")

    def test_adjacent_transposition_is_caught(self):
        # 39 -> 93 at the start of a valid number — the error class
        # plain mod-10 schemes miss and Verhoeff was designed to catch
        assert not verhoeff_valid("937788000234")

    def test_non_digits_rejected(self):
        assert not verhoeff_valid("39778800023A")
        assert not verhoeff_valid("")


# ---------------------------------------------------------------------------
# Aadhaar validation
# ---------------------------------------------------------------------------
class TestAadhaar:
    def test_valid_number_passes_all_checks(self):
        result = validate_aadhaar("3977 8800 0234")     # spaced, as printed
        assert result["passed"]
        assert result["normalized"] == "397788000234"
        assert result["checks"] == ["length_ok", "first_digit_ok", "verhoeff_ok"]

    def test_spaces_and_hyphens_normalized(self):
        assert validate_aadhaar("3977-8800-0234")["passed"]
        assert validate_aadhaar("3977 88000234")["passed"]   # OCR ate one space

    def test_first_digit_zero_or_one_rejected(self):
        # UIDAI never issues numbers starting 0 or 1 — the Demo User
        # specimen card (1234 5678 9012) fails exactly here.
        result = validate_aadhaar("123456789012")
        assert not result["passed"]
        assert "first_digit_ok" not in result["checks"]
        assert "0 or 1" in result["reason"]

    def test_wrong_length_rejected(self):
        assert not validate_aadhaar("39778800023")["passed"]      # 11 digits
        assert not validate_aadhaar("3977880002345")["passed"]    # 13 digits
        assert not validate_aadhaar("")["passed"]

    def test_checksum_failure_rejected_with_reason(self):
        result = validate_aadhaar("397788000235")
        assert not result["passed"]
        assert "Verhoeff" in result["reason"]


# ---------------------------------------------------------------------------
# PAN validation
# ---------------------------------------------------------------------------
class TestPan:
    def test_valid_individual_pan(self):
        result = validate_pan("ABCPE1234F")
        assert result["passed"]
        assert result["holder_type"] == "Individual"
        assert result["individual"] is True

    def test_lowercase_normalized(self):
        assert validate_pan("abcpe1234f")["passed"]

    def test_company_pan_valid_but_not_individual(self):
        result = validate_pan("ABCCE1234F")
        assert result["passed"]
        assert result["holder_type"] == "Company"
        assert result["individual"] is False

    def test_structural_violations_rejected(self):
        assert not validate_pan("AB1PE1234F")["passed"]   # digit in letter block
        assert not validate_pan("ABCPE12345")["passed"]   # digit where letter due
        assert not validate_pan("ABCPE123F")["passed"]    # too short
        assert not validate_pan("")["passed"]


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
class TestValidateDocument:
    def test_routes_aadhaar(self):
        result = validate_document({"id_type": "AADHAAR",
                                    "id_number": "397788000234"})
        assert result["passed"] and result["id_type"] == "AADHAAR"

    def test_routes_pan(self):
        result = validate_document({"id_type": "PAN", "id_number": "ABCPE1234F"})
        assert result["passed"] and result["id_type"] == "PAN"

    def test_missing_number_fails_gracefully(self):
        result = validate_document({"id_type": "AADHAAR", "id_number": None})
        assert not result["passed"]
        assert "No ID number" in result["reason"]

    def test_unknown_type_fails_gracefully(self):
        result = validate_document({"id_type": "PASSPORT",
                                    "id_number": "X1234567"})
        assert not result["passed"]

    def test_empty_input_does_not_crash(self):
        assert not validate_document({})["passed"]
        assert not validate_document(None)["passed"]