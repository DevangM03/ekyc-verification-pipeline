"""
src/verifier.py — The orchestrator. The ONLY module app.py talks to.

Runs the stages in order, degrades gracefully when a stage fails, and
assembles one final report. All decision policy lives HERE — no other
module decides anything about the overall verdict.

DECISION POLICY (the part to be able to defend in an interview):

  REJECTED       -> only on AFFIRMATIVE fraud signals:
                      - face clearly does not match (NO_MATCH)
                      - liveness says the selfie is a spoof
  MANUAL_REVIEW  -> on AMBIGUITY, never auto-rejected:
                      - no face found, borderline similarity,
                      - ID number missing or failing checksum (the most
                        common cause is OCR misreading ONE digit — treating
                        that as fraud would reject legitimate users),
                      - document type undetected
  VERIFIED       -> requires ALL of: document well-formed, face MATCH,
                    liveness passed (or module disabled)

  In short: reject on evidence, escalate on doubt. This mirrors how
  production KYC queues actually work — and it is the strict-but-fair
  asymmetry a fintech wants (a false accept is fraud; a false reject is
  a lost customer).
"""

import logging
import time

import config
from src import preprocessing, ocr_engine, field_parser, document_validator, face_matcher

logger = logging.getLogger(__name__)


def verify(id_source, selfie_source) -> dict:
    """
    Run the full eKYC pipeline.

    Input : two image sources (file paths or raw bytes from Streamlit).
    Output: report dict — see _report() for the exact shape.
    """
    reasons, warnings = [], []
    stages = {}
    started = time.perf_counter()

    # ---- Stage 0: Preprocessing (hard gate — nothing works without images)
    try:
        with _timed(stages, "preprocessing"):
            id_images = preprocessing.preprocess(id_source)
            selfie_images = preprocessing.preprocess(selfie_source)
    except ValueError as error:
        return _report(config.VERDICT_MANUAL_REVIEW,
                       [f"Input image unusable: {error}"], warnings, stages, started)

    # ---- Stage 1: OCR on the document
    with _timed(stages, "ocr"):
        ocr_output = ocr_engine.extract_text(id_images["ocr_ready"])
    stages["ocr"]["lines_kept"] = len(ocr_output["lines"])
    stages["ocr"]["lines_dropped"] = ocr_output["dropped"]

    # ---- Stage 2: Field parsing
    with _timed(stages, "parsing"):
        fields = field_parser.parse_fields(ocr_output)
    stages["parsing"]["fields"] = fields
    warnings.extend(fields["warnings"])

    # ---- Stage 3: Document validation
    with _timed(stages, "document_validation"):
        doc_validation = document_validator.validate_document(fields)
    stages["document_validation"]["result"] = doc_validation
    if not doc_validation["passed"]:
        # Ambiguity, not proof of fraud — see decision policy above.
        reasons.append(f"Document check: {doc_validation['reason']}")

    # ---- Stage 4: Face matching (color originals, never the OCR variants)
    with _timed(stages, "face_match"):
        face_result = face_matcher.match_faces(id_images["original"],
                                               selfie_images["original"])
    stages["face_match"]["result"] = face_result
    warnings.extend(face_result["warnings"])

    # ---- Stage 5: Liveness (optional, amputatable, never crashes the run)
    liveness_result = None
    if config.LIVENESS_ENABLED:
        try:
            with _timed(stages, "liveness"):
                from src import liveness_detector
                liveness_result = liveness_detector.check(selfie_images["original"])
            stages["liveness"]["result"] = liveness_result
        except Exception as error:
            warnings.append(f"Liveness module unavailable ({error}) — skipped")
            logger.warning("Liveness skipped: %s", error)

    # ---- Decision
    verdict = _decide(doc_validation, face_result, liveness_result, reasons)
    return _report(verdict, reasons, warnings, stages, started)


# ---------------------------------------------------------------------------
# Decision policy
# ---------------------------------------------------------------------------
def _decide(doc_validation: dict, face_result: dict, liveness_result, reasons: list) -> str:
    # 1. Affirmative fraud signals -> REJECTED
    if face_result["status"] == "NO_MATCH":
        reasons.append("Face on ID does not match the selfie")
        return config.VERDICT_REJECTED
    if liveness_result and not liveness_result["passed"]:
        reasons.append(f"Liveness check failed: {liveness_result['reason']}")
        return config.VERDICT_REJECTED

    # 2. Ambiguity -> MANUAL_REVIEW
    if face_result["status"] in ("FAILED", "BORDERLINE"):
        reasons.append(f"Face match inconclusive: {face_result['reason']}")
        return config.VERDICT_MANUAL_REVIEW
    if not doc_validation["passed"]:
        return config.VERDICT_MANUAL_REVIEW   # reason already recorded above

    # 3. Everything held -> VERIFIED
    reasons.append("Document well-formed, face matched"
                   + (", liveness passed" if liveness_result else ""))
    return config.VERDICT_VERIFIED


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
class _timed:
    """Context manager: records per-stage wall time into the stages dict —
    'which stage is slow' is the first production question anyone asks."""

    def __init__(self, stages: dict, name: str):
        self.stages, self.name = stages, name

    def __enter__(self):
        self.start = time.perf_counter()
        self.stages[self.name] = {}
        return self

    def __exit__(self, *exc):
        self.stages[self.name]["seconds"] = round(time.perf_counter() - self.start, 3)
        return False   # never swallow exceptions — callers handle them


def _report(verdict: str, reasons: list, warnings: list, stages: dict, started: float) -> dict:
    report = {
        "verdict": verdict,
        "reasons": reasons,
        "warnings": warnings,
        "stages": stages,
        "total_seconds": round(time.perf_counter() - started, 3),
    }
    logger.info("Verdict: %s (%.2fs) | reasons: %s",
                verdict, report["total_seconds"], "; ".join(reasons) or "-")
    return report