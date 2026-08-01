"""
src/face_matcher.py — Stage 4: Is the selfie the person on the ID?

Pipeline: detect faces in both images -> pick the right face in each ->
ArcFace embeddings -> cosine distance -> three-way verdict.

Deliberate design decision: we do NOT use DeepFace.verify() end-to-end,
even though it exists. We run detection and embedding as SEPARATE steps:

  - verify() hides how many faces it found; we need that (two faces in a
    selfie is a fraud signal worth flagging, not hiding).
  - verify() with enforce_detection=False silently embeds the WHOLE IMAGE
    when no face is found — producing a garbage distance that looks like a
    real answer. Explicit detection lets us fail loudly instead.
  - Separate steps mean separate error messages: "no face on document" and
    "no face in selfie" are different user problems.

The ID-card face is the hard case: small, low-resolution, often behind a
hologram. RetinaFace handles it best; OpenCV's Haar cascade is the fast
fallback if RetinaFace's model fails to load.
"""

import logging

import numpy as np

import config

logger = logging.getLogger(__name__)

# Detection confidence floor — extract_faces returns a confidence per face;
# below this we treat the "face" as a false positive (logos, hologram ghosts).
_DETECTION_CONFIDENCE_FLOOR = 0.50


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------
def _detect_faces(image: np.ndarray, label: str) -> list:
    """
    Detect faces with RetinaFace, falling back to OpenCV if it fails to
    load. Returns a list of face dicts sorted LARGEST FIRST:
        {"crop": float array (aligned face), "area": int, "confidence": float}
    """
    from deepface import DeepFace  # deferred: heavy import, load on first use

    for backend in (config.DETECTOR_BACKEND, config.DETECTOR_FALLBACK):
        try:
            detections = DeepFace.extract_faces(
                img_path=image,
                detector_backend=backend,
                enforce_detection=False,   # we do our own "no face" handling
                align=True,                # eye-alignment before embedding
            )
            faces = []
            for detection in detections:
                confidence = float(detection.get("confidence", 0))
                if confidence < _DETECTION_CONFIDENCE_FLOOR:
                    continue
                region = detection["facial_area"]
                faces.append({
                    "crop": detection["face"],
                    "area": int(region["w"]) * int(region["h"]),
                    "confidence": confidence,
                })
            faces.sort(key=lambda face: face["area"], reverse=True)
            logger.info("%s: %d face(s) via %s", label, len(faces), backend)
            return faces
        except Exception as error:                     # backend failed to load/run
            logger.warning("%s: detector '%s' failed (%s) — trying fallback",
                           label, backend, error)

    return []


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------
def _embed(face_crop: np.ndarray) -> np.ndarray:
    """
    ArcFace embedding of an ALREADY-CROPPED face.
    detector_backend='skip' is the key argument: it tells DeepFace not to
    re-detect inside the crop (which fails on tight crops) and just embed.
    Output: unit-normalized 512-dim vector.
    """
    from deepface import DeepFace

    representation = DeepFace.represent(
        img_path=(face_crop * 255).astype(np.uint8)
                 if face_crop.dtype != np.uint8 else face_crop,
        model_name=config.FACE_MODEL,
        detector_backend="skip",
        enforce_detection=False,
    )
    vector = np.array(representation[0]["embedding"], dtype=np.float64)
    return vector / np.linalg.norm(vector)


def _cosine_distance(vector_a: np.ndarray, vector_b: np.ndarray) -> float:
    """Both vectors are unit-normalized, so distance = 1 - dot product."""
    return float(1.0 - np.dot(vector_a, vector_b))


# ---------------------------------------------------------------------------
# Entry point used by verifier.py
# ---------------------------------------------------------------------------
def match_faces(id_image: np.ndarray, selfie_image: np.ndarray) -> dict:
    """
    Full Stage-4 pipeline. Returns:
    {
        "status":  "MATCH" | "NO_MATCH" | "BORDERLINE" | "FAILED",
        "distance": float | None,        # cosine distance, lower = more similar
        "threshold": float,
        "id_faces_found": int, "selfie_faces_found": int,
        "warnings": [str], "reason": str,
    }

    Face selection policy:
      - ID image     : take the LARGEST detected face (the portrait photo;
                       smaller detections are hologram ghosts/watermarks).
      - Selfie       : take the largest, but WARN if more than one face —
                       a second person in frame is a legitimate fraud signal.
    """
    warnings = []

    id_faces = _detect_faces(id_image, label="ID document")
    selfie_faces = _detect_faces(selfie_image, label="Selfie")

    base = {"threshold": config.FACE_DISTANCE_THRESHOLD,
            "id_faces_found": len(id_faces),
            "selfie_faces_found": len(selfie_faces),
            "warnings": warnings}

    if not id_faces:
        return {**base, "status": "FAILED", "distance": None,
                "reason": "No face detected on the ID document — photo may be too small, glared, or obscured"}
    if not selfie_faces:
        return {**base, "status": "FAILED", "distance": None,
                "reason": "No face detected in the selfie"}

    if len(selfie_faces) > 1:
        warnings.append(f"{len(selfie_faces)} faces detected in selfie — using the largest; "
                        "multiple people in frame is a manual-review signal")
    if len(id_faces) > 1:
        warnings.append(f"{len(id_faces)} face-like regions on ID — using the largest "
                        "(smaller ones are usually hologram/watermark ghosts)")

    try:
        distance = _cosine_distance(_embed(id_faces[0]["crop"]),
                                    _embed(selfie_faces[0]["crop"]))
    except Exception as error:
        logger.exception("Embedding failed")
        return {**base, "status": "FAILED", "distance": None,
                "reason": f"Embedding failed: {error}"}

    # Three-way verdict — the band between the strict threshold and
    # DeepFace's benchmarked 0.68 goes to a human, not a coin flip.
    if distance <= config.FACE_DISTANCE_THRESHOLD:
        status, reason = "MATCH", "Face on ID matches the selfie"
    elif distance <= config.FACE_MANUAL_REVIEW_BAND:
        status, reason = "BORDERLINE", ("Similarity falls in the manual-review band — "
                                        "could be the same person aged/lit differently, or a lookalike")
    else:
        status, reason = "NO_MATCH", "Face on ID does not match the selfie"

    logger.info("Face match: distance=%.4f -> %s", distance, status)
    return {**base, "status": status, "distance": round(distance, 4), "reason": reason}