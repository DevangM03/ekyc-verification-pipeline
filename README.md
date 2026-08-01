# eKYC Verification Pipeline

An end-to-end identity verification system for Indian government IDs, built in Python. Upload an ID document (Aadhaar / PAN) and a selfie; the pipeline reads the document, validates it mathematically, matches the face on the card against the selfie, and returns an explainable three-way verdict: **VERIFIED / REJECTED / MANUAL_REVIEW**.

Built as a working miniature of production eKYC systems used by banks and fintechs for digital onboarding.

> **Demo scope & ethics:** tested exclusively on publicly available *specimen* documents and stock photographs. No real identity documents or personal data are used or stored. Document validation proves numbers are *well-formed*, not *government-issued* — issuance verification requires UIDAI/NSDL APIs, which is out of scope by design.

---

## Pipeline

```
                        ID document image                    Selfie image
                               |                                  |
                    +----------v----------+                       |
                    | 0. PREPROCESSING    |<----------------------+
                    | load - validate -   |
                    | resize - CLAHE -    |   one input, two outputs:
                    | denoise - deskew    |   color original -> face match
                    +----------+----------+   processed gray  -> OCR
                               |
                    +----------v----------+
                    | 1. OCR (PaddleOCR)  |  text lines + confidences;
                    +----------+----------+  low-confidence lines dropped
                               |             before parsing
                    +----------v----------+
                    | 2. FIELD PARSER     |  doc-type detection (scored),
                    | regex + positional  |  ID number, name, DOB, gender
                    +----------+----------+
                               |
                    +----------v----------+
                    | 3. VALIDATION       |  Aadhaar: Verhoeff checksum
                    | (pure logic)        |  PAN: structure + holder type
                    +----------+----------+
                               |
                    +----------v----------+
                    | 4. FACE MATCH       |  RetinaFace detect ->
                    | (ArcFace, cosine)   |  ArcFace embed -> distance
                    +----------+----------+
                               |
                    +----------v----------+
                    | 5. LIVENESS         |  passive anti-spoofing
                    | (optional module)   |  (see Known Limitations)
                    +----------+----------+
                               |
                    +----------v----------+
                    | VERDICT + REPORT    |  reasons, warnings,
                    +---------------------+  per-stage timings
```

## Decision policy

The orchestrator (`src/verifier.py`) applies one rule: **reject on evidence, escalate on doubt.**

| Signal | Verdict |
|---|---|
| Face clearly does not match (distance > 0.68) | REJECTED |
| Liveness reports spoof | REJECTED |
| Face borderline (0.60-0.68), no face found, ID number missing or failing checksum, doc type undetected | MANUAL_REVIEW |
| Document well-formed + face match (<= 0.60) + liveness passed/disabled | VERIFIED |

Two deliberate asymmetries:

- **The threshold is stricter than the model's benchmark.** DeepFace's tuned ArcFace threshold is 0.68 cosine distance; this system verifies only below 0.60 and routes the 0.60-0.68 band to a human. In eKYC a false accept is fraud; a false reject is a retry.
- **A failed checksum is *not* auto-rejected.** The most common cause of a Verhoeff failure in practice is OCR misreading one digit — treating that as fraud would reject legitimate users for the system's own reading errors. Ambiguity goes to the review queue.

## Measured results (specimen inputs)

| Check | Result |
|---|---|
| Document type detection | AADHAAR, via keyword + ID-pattern scoring |
| ID number extraction | `3977 8800 0234` @ 0.97 OCR confidence |
| Verhoeff validation | **PASS** — UIDAI's specimen number carries a genuine checksum (verified independently by this implementation) |
| Name extraction | Correct *line* found positionally; characters partially garbled by OCR on the scanned card ("Deepnk Vasantsurvo" vs "Deepak Vasant Surve") — see Limitations |
| Year-of-birth fallback | Fired correctly on a card printing only YoB (no full DOB) |
| Face match, different people | cosine distance **0.9070** -> NO_MATCH -> REJECTED |
| Face match, identical image | cosine distance **0.0000** -> MATCH; verdict still MANUAL_REVIEW because the document failed — a matched face cannot override an unverifiable document |
| Unit tests | 31/31 passing (`pytest tests/ -v`, <0.1s) |

## Engineering decisions worth noting

- **Explicit detect -> embed instead of `DeepFace.verify()`.** The one-liner hides face counts (two faces in a selfie is a fraud signal) and silently embeds the whole image when no face is found, returning a garbage distance that looks like an answer. Separate steps fail loudly with specific reasons.
- **Verhoeff implemented from scratch** (dihedral group D5). Its non-commutative multiplication catches 100% of single-digit errors *and* adjacent transpositions — the property plain mod-10 schemes lack, and the reason UIDAI uses it as Aadhaar's 12th digit. Covered by unit tests including the transposition case.
- **No binarization before OCR.** PaddleOCR's detector is trained on natural images and degrades on hard-thresholded input; preprocessing stops at CLAHE + mild denoise + confidence-gated deskew. More preprocessing is not always better — know what the downstream model expects.
- **Confidence filtering before parsing.** Low-confidence OCR lines are dropped before regex ever runs, because a misread blur can look exactly like an ID number.
- **Every magic number lives in `config.py`** with a comment explaining the choice.
- **Amputatable liveness.** The module is isolated behind a config flag and a try/except in the orchestrator; its failure degrades to a warning, never a crash. This design was validated live — twice — during development.

## Dependency notes (the war stories)

The pinned `requirements.txt` is the empirically tested intersection of three ML frameworks in one process:

- `protobuf==3.20.3` — Paddle 2.6 ships protos for the 3.20 line; TensorFlow >=2.16 demands >=6.x. TF 2.13.1 is the newest TF satisfied by 3.20.3, putting both frameworks in one window.
- `numpy==1.24.3` / `pandas==2.0.3` — TF 2.13's numpy ceiling, and the pandas that accepts it.
- `typing_extensions>=4.10` — TF 2.13 downgrades it; Streamlit needs `TypeIs`. The upgrade is safe (TF's pin is precautionary).
- **torch + PaddlePaddle cannot coexist in this process on Windows.** Torch imported last fails (`WinError 127`, `shm.dll`); imported first, Paddle inference crashes natively. Root cause: conflicting bundled OpenMP/MKL runtimes. This is why liveness is disabled by default (below).

## Known limitations (honest ones)

1. **Liveness is implemented but disabled by default on Windows** (`LIVENESS_ENABLED` in `config.py`) due to the torch/Paddle native DLL conflict above. The module (`src/liveness_detector.py`) wraps the Silent-Face/MiniFASNet passive anti-spoofing model via DeepFace and runs where the frameworks coexist. The production fix is **process isolation** — run liveness as a separate service so the frameworks never share an address space.
2. **Name extraction is only as good as OCR.** The positional heuristic reliably finds the correct line, but characters can be garbled on soft scans. Production systems apply fuzzy matching (edit distance) against the user-entered name rather than trusting OCR verbatim.
3. **Well-formed != issued.** Verhoeff proves internal consistency, not that UIDAI issued the number to this person.
4. **Passive liveness only.** Single-frame anti-spoofing catches print/replay attacks, not 3D masks or injection attacks. Production systems layer active challenges and capture-source attestation on top.
5. **Single-frame, two-image flow.** No video, no document tamper/forgery detection (ELA), no QR-code decoding of the Aadhaar secure QR — all natural extensions.

## Project structure

```
ekyc-verification-pipeline/
+-- app.py                     # Streamlit UI — presentation only
+-- config.py                  # every tunable, with rationale comments
+-- requirements.txt           # pinned, empirically tested set
+-- src/
|   +-- preprocessing.py       # load, resize, CLAHE, denoise, deskew
|   +-- ocr_engine.py          # PaddleOCR wrapper (lazy singleton)
|   +-- field_parser.py        # doc-type scoring, regex + positional extraction
|   +-- document_validator.py  # Verhoeff + PAN structural validation
|   +-- face_matcher.py        # RetinaFace -> ArcFace -> cosine, 3-way verdict
|   +-- liveness_detector.py   # passive anti-spoofing (optional module)
|   +-- verifier.py            # orchestrator + decision policy
+-- tests/
|   +-- test_validator.py      # Verhoeff + PAN/Aadhaar validation tests
|   +-- test_parser.py         # doc-type detection + field extraction tests
|                              # (31 tests total on the pure-logic core)
+-- samples/
    +-- ids/                   # specimen cards (public, dummy data)
    +-- selfies/               # stock photographs
```

## Setup & run

Python 3.11 recommended (developed and tested on 3.11 / Windows).

```bash
git clone <this-repo>
cd ekyc-verification-pipeline
pip install -r requirements.txt
streamlit run app.py
```

First run downloads pretrained weights (PaddleOCR ~16 MB, RetinaFace 119 MB, ArcFace 137 MB) to user-level caches; subsequent runs use the cache. Test inputs are provided in `samples/`.

Run the tests:

```bash
pytest tests/ -v
```

## Stack

Python - OpenCV - PaddleOCR - DeepFace (ArcFace, RetinaFace) - NumPy - Streamlit - pytest
