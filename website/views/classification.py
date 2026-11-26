import base64
import hashlib
import html
import logging

import streamlit as st

from services.explainability import explain
from services.inference_service import analyze, prediction_csv
from services.inputs import EXTENSIONS, ImageInputError, find_samples, inspect_image, rgb_image
from services.model_service import ModelError
from services.project import CLASS_INFO, EGYPT, EURO, MODELS, MS, SAMPLES_DIR, WEBSITE, label_name

LOGGER = logging.getLogger(__name__)
DESCRIPTIONS = {
    EGYPT: "Four classes from Egyptian satellite patches, including desert and built-up land.",
    EURO: "Ten EuroSAT classes, including forests, crops and developed land.",
}

@st.cache_data(show_spinner=False)
def hero_image():
    return base64.b64encode((WEBSITE / "assets/eurosat_river.jpg").read_bytes()).decode("ascii")

@st.cache_data(show_spinner=False, max_entries=4, ttl=30)
def sample_inventory(directory, system):
    return find_samples(directory, system)

@st.cache_data(show_spinner=False, max_entries=6)
def inspected(filename, payload):
    return inspect_image(filename, payload)

def rank_list(prediction):
    rows = []
    for name, score in prediction.top:
        label, _, color = CLASS_INFO[name]
        rows.append(
            f'<li><div class="rank-label"><span>{html.escape(label)}</span><span>{score:.2%}</span></div>'
            f'<div aria-hidden="true" class="rank-track"><i style="width:{score:.4%};background:{color}"></i></div></li>'
        )
    st.html('<ol class="rank-list">' + "".join(rows) + "</ol>")

def render_result(record, info, system, payload, confirmed):
    outcome = record["analysis"]
    prediction = outcome.prediction
    label, description, color = CLASS_INFO[prediction.class_name]
    with st.container(border=True, key="analysis_result"):
        st.subheader("Classification result")
        image_column, score_column = st.columns([1, 1.35], gap="large")
        with image_column:
            st.image(outcome.preview, width="stretch", alt="Satellite image analyzed by the model",
                     caption="RGB preview from verified bands B04, B03 and B02"
                     if info.modality == MS else "Original uploaded or selected image")
        with score_column:
            st.html(f'<div class="class-result" style="--class-color:{color}">{html.escape(label)}</div>')
            st.write(description)
            st.metric("Model Score", f"{prediction.score:.2%}")
            st.caption("The model score is uncalibrated. It does not guarantee the prediction is correct.")
            st.markdown("**Top three predictions**")
            rank_list(prediction)
            st.download_button("Download prediction CSV", prediction_csv(outcome, info, system),
                               file_name="sentinel2_prediction.csv", mime="text/csv", on_click="ignore")

        with st.expander("Advanced Details"):
            spec = MODELS[outcome.experiment]
            st.write(f"**Model:** {spec.experiment} · {spec.title} · {spec.initialization}")
            st.write(f"**Input:** {info.width} × {info.height} · {info.channels} channels · {info.format}")
            st.write(f"**Preprocessing:** {outcome.input_size} × {outcome.input_size} · {outcome.normalization}")
            st.write(f"**Model forward time:** {prediction.inference_ms:.1f} ms on this CPU.")
            st.caption("Grad-CAM highlights regions associated with the predicted class.")
            if info.modality == MS:
                st.caption("The explanation uses all 13 bands and overlays their spatial attribution on the RGB preview.")
            if st.button("Generate Grad-CAM", key="analyze_cam"):
                with st.spinner("Computing the explanation…"):
                    try:
                        overlay = explain(outcome, info, payload, confirmed)
                        record["overlay"] = overlay
                        record["explanation_status"] = "ready" if overlay is not None else "flat"
                    except ModelError as error:
                        st.warning(str(error))
                    except Exception:
                        LOGGER.exception("Grad-CAM failed")
                        st.warning("A Grad-CAM explanation could not be generated for this input.")
            if record.get("explanation_status") == "ready":
                st.image(record["overlay"], caption="Grad-CAM overlay for the predicted class", width=440, alt="Grad-CAM attribution on the satellite image")
            elif record.get("explanation_status") == "flat":
                st.info("The model produced no positive spatial contrast for this explanation.")

def choose_source(system):
    mode = st.radio("Image source", ["Upload an image", "Try a project sample"],
                    horizontal=True, label_visibility="collapsed", key="image_source")
    if mode == "Upload an image":
        file = st.file_uploader("Satellite image", type=list(EXTENSIONS), max_upload_size=20,
                                label_visibility="collapsed")
        return (file.name, file.getvalue()) if file else (None, None)
    samples = sample_inventory(SAMPLES_DIR, system)
    if not samples:
        st.info("No labeled samples were found for this classification system. You can upload an image instead.")
        return None, None
    selected = st.selectbox("Labeled project samples", range(len(samples)),
                            format_func=lambda index: f"{label_name(samples[index].label)} · {samples[index].name}",
                            index=None, placeholder="Choose a satellite patch")
    st.caption("Project samples are for trying the workflow. They are part of the existing project data.")
    if selected is None:
        return None, None
    sample = samples[selected]
    return sample.name, sample.path.read_bytes()

def render():
    st.html(
        '<section class="hero"><div class="hero-copy"><h1>Classify satellite imagery</h1>'
        '<p>AI-Powered Satellite Land Cover Classification &amp; Analytics</p></div>'
        f'<figure><img src="data:image/jpeg;base64,{hero_image()}" alt="Satellite view of a river and surrounding developed land">'
        '<figcaption>EuroSAT RGB training patch</figcaption></figure></section>'
    )
    flow, source = st.columns([1, 1.4], gap="medium")
    with flow:
        with st.container(border=True, key="analysis_input"):
            st.subheader("Classification system")
            system = st.radio("Choose a classification system", [EGYPT, EURO],
                              label_visibility="collapsed", key="chosen_system")
            st.caption(DESCRIPTIONS[system])
    with source:
        with st.container(border=True, key="analysis_source"):
            st.subheader("Satellite image")
            try:
                filename, payload = choose_source(system)
            except OSError:
                st.warning("This project sample could not be opened. Refresh the app or upload an image.")
                filename, payload = None, None

    identity = None
    info = None
    confirmed = False
    if payload is not None:
        try:
            info = inspected(filename, payload)
            if info.modality == MS and system == EGYPT:
                st.error("Egyptian Land Cover supports RGB. Choose EuroSAT Land Cover for a compatible 13-band TIFF.")
                info = None
        except ImageInputError as error:
            st.error(str(error))

    if info is not None:
        digest = hashlib.sha256(payload).hexdigest()
        st.caption(f"{info.modality} detected · {info.width} × {info.height} pixels · {info.format}")
        if info.modality == MS:
            ordering = "with complete Sentinel-2 band names" if info.band_names_present else "in official EuroSAT band order"
            confirmed = st.checkbox(
                f"I confirm this file contains 13 EuroSAT-compatible bands {ordering}, "
                "stored as original unsigned digital values.",
                key=f"tiff_confirm_{digest}",
            )
            with st.expander("Multispectral input requirements"):
                st.code("B01, B02, B03, B04, B05, B06, B07, B08, B09, B10, B11, B12, B8A", language=None)
                st.caption("This is the checkpoint order. Named bands can appear in a different order and are reordered by "
                           "the deployment module. Confirm the source and encoding before using an unnamed raster.")
        if info.modality != MS or confirmed:
            identity = (system, info.filename, digest, confirmed)

    if st.button("Analyze Image", type="primary", disabled=identity is None, key="analyze_image"):
        st.session_state.pop("analysis_record", None)
        with st.spinner("Analyzing the satellite image…"):
            try:
                analysis = analyze(system, info, payload, confirmed)
                st.session_state["analysis_record"] = {"key": identity, "analysis": analysis}
            except (ImageInputError, ModelError) as error:
                st.error(str(error))
            except Exception as error:
                LOGGER.exception("Prediction failed")
                if isinstance(error, ValueError) and "no valid pixels" in str(error).lower():
                    st.error("The multispectral image contains no valid pixels.")
                else:
                    st.error("The image could not be analyzed. Confirm its format and run the local integration checks.")

    record = st.session_state.get("analysis_record")
    if record and identity is not None and record["key"] == identity:
        render_result(record, info, system, payload, confirmed)
    elif info is not None and info.modality != MS:
        st.image(rgb_image(payload, info.format), caption="Image ready to analyze", width=240, alt="Selected satellite image")
