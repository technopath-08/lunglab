import os
import sys
import tempfile
import requests
import streamlit as st
from PIL import Image

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

st.set_page_config(page_title="LungLab — Chest X-ray AI", layout="centered")

st.title("🫁 LungLab")
st.subheader("Chest X-ray Detection System with Grad-CAM Explainability")
st.warning(
    "This system is for academic/research demonstration only. "
    "It is not a substitute for professional medical diagnosis."
)

patient_name = st.text_input("Patient Name")
patient_age = st.number_input("Patient Age", min_value=1, max_value=120, step=1)
patient_gender = st.selectbox("Gender", ["Male", "Female", "Other"])
st.write("Upload a chest X-ray image to get prediction")

uploaded_file = st.file_uploader("📤 Upload X-ray Image", type=["png", "jpg", "jpeg"])


@st.cache_resource
def load_predictor_artifacts():
    from models.predict import load_class_labels, load_latest_model, predict_image

    model = load_latest_model()
    class_names = load_class_labels()
    return model, class_names, predict_image


def run_local_inference(image_path: str) -> dict:
    model, class_names, predict_image = load_predictor_artifacts()
    return predict_image(image_path, model, class_names)


if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
        image.save(tmp.name)
        temp_path = tmp.name

    st.info("🔍 Running AI Prediction...")

    api_url = ""
    try:
        api_url = str(st.secrets.get("API_URL", "")).strip()
    except Exception:
        api_url = os.getenv("API_URL", "").strip()

    try:
        if api_url:
            with open(temp_path, "rb") as f:
                files = {"file": f}
                form_data = {
                    "patient_name": patient_name,
                    "patient_age": patient_age,
                    "patient_gender": patient_gender,
                }
                response = requests.post(api_url, files=files, data=form_data, timeout=60)
                response.raise_for_status()
                data = response.json()
        else:
            result = run_local_inference(temp_path)
            data = {"success": True, "result": result}
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.stop()
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass

    if not data.get("success"):
        st.error(f"API Error: {data.get('error', 'Unknown error')}")
        st.stop()

    result = data["result"]
    st.success("✅ Prediction Complete")

    confidence_raw = float(result["confidence"])
    confidence_percent = confidence_raw * 100 if confidence_raw <= 1.0 else confidence_raw

    st.subheader("🧠 Result")
    st.write(f"**Class:** {result['class_name']}")
    st.write(f"**Confidence:** {confidence_percent:.2f}%")

    if confidence_percent >= 90:
        st.success("🟢 High confidence prediction")
    elif confidence_percent >= 70:
        st.warning("🟡 Moderate confidence prediction")
    else:
        st.error("🔴 Low confidence prediction")

    if result.get("top_2"):
        st.subheader("🔝 Top-2 Predictions")
        for item in result["top_2"]:
            st.write(f"{item['class']} → {float(item['probability']):.4f}")

    gradcam_path = result.get("gradcam_path")
    if gradcam_path and os.path.exists(gradcam_path):
        st.subheader("🔥 Grad-CAM Visualization")
        st.image(gradcam_path, caption="Model Focus Area", use_container_width=True)

    pdf_path = result.get("pdf_path")
    if pdf_path and os.path.exists(pdf_path):
        with open(pdf_path, "rb") as f:
            st.download_button(
                label="📄 Download Report",
                data=f.read(),
                file_name=os.path.basename(pdf_path),
                mime="application/pdf",
            )