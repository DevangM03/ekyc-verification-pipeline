"""
src/liveness_detector.py — Stage 5: Passive liveness (anti-spoofing).

Answers one question about the SELFIE: is this a live person in front of a
camera, or a presentation attack (printed photo, phone-screen replay)?

"Passive" = decided from a single frame using texture, moiré, and
reflection cues — no blink/turn-your-head challenge. We use the
Silent-Face-Anti-Spoofing model (MiniVision) via DeepFace's built-in
anti_spoofing support, which runs it under the hood (PyTorch required).

This module is deliberately AMPUTATABLE: verifier.py wraps the call in
try/except, and config.LIVENESS_ENABLED is the kill switch. If torch is
missing or weights fail to download, the pipeline degrades to a warning —
it never crashes the run.

Honest limitation for the README: single-frame passive liveness catches
print/replay attacks; it does NOT defend against high-quality 3D masks or
injection attacks. Production systems layer active + passive + capture-
source checks. Ours is the passive layer only.
"""

import logging

import numpy as np

import config

logger = logging.getLogger(__name__)


def check(selfie_image: np.ndarray) -> dict:
    """
    Run passive liveness on the selfie (color BGR array).

    Returns:
    {
        "passed": bool,          # True = looks like a live capture
        "score":  float,         # model's confidence the face is real, 0..1
        "threshold": float,
        "reason": str,
    }

    Raises on missing dependencies / model failure — the verifier catches
    everything and converts it into a pipeline warning, per the
    amputatable-module design.
    """
    from deepface import DeepFace  # deferred heavy import, as elsewhere

    detections = DeepFace.extract_faces(
        img_path=selfie_image,
        detector_backend=config.DETECTOR_BACKEND,
        enforce_detection=False,
        anti_spoofing=True,        # <- switches on the Fasnet/Silent-Face model
    )

    faces = [d for d in detections
             if float(d.get("confidence", 0)) > 0.5 and "is_real" in d]
    if not faces:
        return {
            "passed": False,
            "score": 0.0,
            "threshold": config.LIVENESS_THRESHOLD,
            "reason": "No face found for liveness analysis",
        }

    # Largest face = our subject (same policy as face_matcher).
    faces.sort(key=lambda d: d["facial_area"]["w"] * d["facial_area"]["h"],
               reverse=True)
    subject = faces[0]

    is_real = bool(subject["is_real"])
    score = float(subject.get("antispoof_score", 0.0))
    passed = is_real and score >= config.LIVENESS_THRESHOLD

    if passed:
        reason = "Selfie appears to be a live capture"
    elif not is_real:
        reason = "Spoof suspected — texture/reflection cues match a printed photo or screen replay"
    else:
        reason = (f"Liveness score {score:.2f} below threshold "
                  f"{config.LIVENESS_THRESHOLD:.2f} — inconclusive capture")

    logger.info("Liveness: is_real=%s score=%.3f -> passed=%s", is_real, score, passed)
    return {"passed": passed, "score": round(score, 3),
            "threshold": config.LIVENESS_THRESHOLD, "reason": reason}