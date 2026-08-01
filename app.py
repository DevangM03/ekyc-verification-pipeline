"""
app.py — Streamlit demo for the eKYC Verification Pipeline.

Presentation ONLY. This file talks to exactly one function:
src.verifier.verify(). If logic ever appears in this file, it cannot be
unit tested — so nothing important is allowed to live here.

Run from the repo root:  streamlit run app.py
"""

import logging

import streamlit as st

import config
from src import verifier

logging.basicConfig(level=config.LOG_LEVEL, format=config.LOG_FORMAT)

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(page_title="eKYC Verification Pipeline",
                   page_icon="🪪", layout="wide")

st.title("🪪 eKYC Verification Pipeline")
st.caption(
    "Upload a government ID (Aadhaar / PAN) and a selfie. The pipeline runs "
    "OCR → field extraction → checksum validation → face matching → liveness, "
    "and returns an explainable verdict. **Demo only — use specimen documents, "
    "never real IDs. Nothing is stored.**"
)

# ---------------------------------------------------------------------------
# Uploads
# ---------------------------------------------------------------------------
left, right = st.columns(2)
with left:
    id_file = st.file_uploader("ID document image", type=["jpg", "jpeg", "png"],
                               key="id_upload")
    if id_file:
        st.image(id_file, caption="ID document", use_container_width=True)
with right:
    selfie_file = st.file_uploader("Selfie image", type=["jpg", "jpeg", "png"],
                                   key="selfie_upload")
    if selfie_file:
        st.image(selfie_file, caption="Selfie", use_container_width=True)

run = st.button("Run verification", type="primary",
                disabled=not (id_file and selfie_file),
                use_container_width=True)

# ---------------------------------------------------------------------------
# Run + render
# ---------------------------------------------------------------------------
if run:
    with st.spinner("Running pipeline — first run downloads model weights, "
                    "so it can take a minute..."):
        report = verifier.verify(id_file.getvalue(), selfie_file.getvalue())

    # ---- Verdict banner
    verdict = report["verdict"]
    if verdict == config.VERDICT_VERIFIED:
        st.success(f"✅ **{verdict}** — identity checks passed")
    elif verdict == config.VERDICT_REJECTED:
        st.error(f"❌ **{verdict}** — affirmative fraud signal detected")
    else:
        st.warning(f"⚠️ **{verdict}** — ambiguous result, route to a human reviewer")

    for reason in report["reasons"]:
        st.markdown(f"- {reason}")

    # ---- Extracted fields
    parsing = report["stages"].get("parsing", {})
    fields = parsing.get("fields", {})
    if fields:
        st.subheader("Extracted fields")
        confidence = fields.get("field_confidence", {})
        rows = []
        for key, label in [("id_type", "Document type"), ("id_number", "ID number"),
                           ("name", "Name"), ("dob", "Date of birth"),
                           ("gender", "Gender")]:
            value = fields.get(key)
            if value:
                shown_conf = confidence.get(key)
                rows.append({"Field": label, "Value": value,
                             "OCR confidence": f"{shown_conf:.2f}" if shown_conf else "—"})
        if rows:
            st.table(rows)
        else:
            st.info("No fields could be extracted from the document.")

    # ---- Face match panel
    face = report["stages"].get("face_match", {}).get("result")
    if face:
        st.subheader("Face match")
        col1, col2, col3 = st.columns(3)
        col1.metric("Status", face["status"])
        col2.metric("Cosine distance",
                    f"{face['distance']:.4f}" if face["distance"] is not None else "—")
        col3.metric("Match threshold", f"≤ {face['threshold']:.2f}")
        st.caption("Lower distance = more similar. Between the threshold and "
                   f"{config.FACE_MANUAL_REVIEW_BAND:.2f} is the manual-review band.")

    # ---- Liveness panel
    liveness = report["stages"].get("liveness", {}).get("result")
    if liveness:
        st.subheader("Liveness")
        col1, col2 = st.columns(2)
        col1.metric("Result", "REAL" if liveness["passed"] else "SPOOF SUSPECTED")
        col2.metric("Score", f"{liveness['score']:.2f}")

    # ---- Warnings
    if report["warnings"]:
        st.subheader("Warnings")
        for warning in report["warnings"]:
            st.markdown(f"- ⚠️ {warning}")

    # ---- Diagnostics
    with st.expander("Diagnostics — per-stage timing and OCR stats"):
        for stage_name, stage_data in report["stages"].items():
            seconds = stage_data.get("seconds")
            line = f"**{stage_name}**"
            if seconds is not None:
                line += f" — {seconds:.3f}s"
            if "lines_kept" in stage_data:
                line += (f" · kept {stage_data['lines_kept']} OCR lines, "
                         f"dropped {stage_data['lines_dropped']}")
            st.markdown(line)
        st.markdown(f"**Total** — {report['total_seconds']:.3f}s")

st.divider()
st.caption("Built with PaddleOCR, DeepFace (ArcFace), OpenCV and Streamlit. "
           "Validation proves documents are well-formed, not government-issued — "
           "see README for scope and limitations.")