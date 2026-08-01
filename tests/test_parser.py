"""
tests/test_parser.py — Unit tests for src/field_parser.py.

The parser consumes the OCR wrapper's output shape, so we feed it
SYNTHETIC lines — no models, no images, millisecond runtime. This is the
payoff of the thin-wrapper design: the parser can be tested without OCR
ever running.

Run from the repo root:  pytest tests/ -v
"""

from src.field_parser import detect_document_type, parse_fields


def make_ocr_output(texts, confidence=0.95):
    """Build the dict ocr_engine.extract_text() would return."""
    lines = [{"text": text, "confidence": confidence, "box": []} for text in texts]
    return {
        "lines": lines,
        "full_text": "\n".join(texts),
        "dropped": 0,
    }


# ---------------------------------------------------------------------------
# Document type detection
# ---------------------------------------------------------------------------
class TestDocumentTypeDetection:
    def test_aadhaar_by_keyword_and_number(self):
        text = "Government of India\n3977 8800 0234"
        assert detect_document_type(text) == "AADHAAR"

    def test_pan_by_keyword_and_number(self):
        text = "INCOME TAX DEPARTMENT\nABCPE1234F"
        assert detect_document_type(text) == "PAN"

    def test_number_alone_is_enough(self):
        # Regex hit scores 2 — outweighs zero keywords
        assert detect_document_type("3977 8800 0234") == "AADHAAR"
        assert detect_document_type("ABCPE1234F") == "PAN"

    def test_no_evidence_returns_none(self):
        assert detect_document_type("hello world, nothing here") is None

    def test_tie_returns_none_not_a_guess(self):
        # One keyword each -> equal score -> refuse to guess
        assert detect_document_type("aadhaar pan") is None


# ---------------------------------------------------------------------------
# Full parse — Aadhaar layout
# ---------------------------------------------------------------------------
class TestAadhaarParsing:
    def test_full_card_parses_all_fields(self):
        ocr = make_ocr_output([
            "Government of India",
            "Deepak Vasant Surve",
            "DOB: 15/08/1990",
            "MALE",
            "3977 8800 0234",
        ])
        fields = parse_fields(ocr)
        assert fields["id_type"] == "AADHAAR"
        assert fields["id_number"] == "3977 8800 0234"
        assert fields["name"] == "Deepak Vasant Surve"
        assert fields["dob"] == "15/08/1990"
        assert fields["gender"] == "MALE"

    def test_name_found_by_walking_up_from_dob(self):
        # Boilerplate directly above the name must be skipped on the walk up
        ocr = make_ocr_output([
            "Unique Identification Authority",
            "Ramesh Kumar",
            "DOB: 01/01/1985",
            "3977 8800 0234",
        ])
        assert parse_fields(ocr)["name"] == "Ramesh Kumar"

    def test_year_of_birth_fallback_with_warning(self):
        ocr = make_ocr_output([
            "Government of India",
            "Deepak Vasant Surve",
            "Year of Birth : 1967",
            "3977 8800 0234",
        ])
        fields = parse_fields(ocr)
        assert fields["dob"] == "1967"
        assert any("Year of Birth" in warning for warning in fields["warnings"])

    def test_female_not_misread_as_male(self):
        # \bmale\b must not fire inside the word FEMALE
        ocr = make_ocr_output([
            "Government of India",
            "Priya Sharma",
            "DOB: 02/02/1992",
            "FEMALE",
            "3977 8800 0234",
        ])
        assert parse_fields(ocr)["gender"] == "FEMALE"


# ---------------------------------------------------------------------------
# Full parse — PAN layout
# ---------------------------------------------------------------------------
class TestPanParsing:
    def test_pan_name_is_first_plausible_line(self):
        # Header boilerplate must be rejected by the blacklist; the first
        # plausible candidate top-down is the holder's name
        ocr = make_ocr_output([
            "INCOME TAX DEPARTMENT",
            "GOVT. OF INDIA",
            "RAHUL SHARMA",
            "ABCPE1234F",
            "15/08/1990",
        ])
        fields = parse_fields(ocr)
        assert fields["id_type"] == "PAN"
        assert fields["id_number"] == "ABCPE1234F"
        assert fields["name"] == "Rahul Sharma"


# ---------------------------------------------------------------------------
# Degradation paths
# ---------------------------------------------------------------------------
class TestDegradation:
    def test_empty_ocr_warns_instead_of_crashing(self):
        fields = parse_fields(make_ocr_output([]))
        assert fields["id_type"] is None
        assert fields["warnings"]          # explicit warning recorded

    def test_detected_type_without_number_warns(self):
        # Keywords say Aadhaar, but no extractable number on the card
        ocr = make_ocr_output([
            "Government of India",
            "Unique Identification Authority of India",
        ])
        fields = parse_fields(ocr)
        assert fields["id_type"] == "AADHAAR"
        assert fields["id_number"] is None
        assert any("could not extract" in warning.lower()
                   for warning in fields["warnings"])

    def test_field_confidences_recorded(self):
        ocr = make_ocr_output([
            "Government of India",
            "Deepak Vasant Surve",
            "DOB: 15/08/1990",
            "3977 8800 0234",
        ], confidence=0.91)
        confidences = parse_fields(ocr)["field_confidence"]
        assert confidences.get("id_number") == 0.91
        assert confidences.get("name") == 0.91