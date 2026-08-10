import streamlit as st
from PIL import Image
import os
import tempfile
import sys
import requests
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
st.set_page_config(page_title="COVID X-ray AI", layout="centered")

st.title("🫁 COVID X-ray Detection System")
patient_name = st.text_input("Patient Name")
patient_age = st.number_input("Patient Age", min_value=1, max_value=120, step=1)
patient_gender = st.selectbox("Gender", ["Male", "Female", "Other"])
st.write("Upload a chest X-ray image to get prediction")

uploaded_file = st.file_uploader("📤 Upload X-ray Image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Save temp image
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
        image.save(tmp.name)
        temp_path = tmp.name

    st.info("🔍 Running AI Prediction...")

    # Run prediction
    url = "http://127.0.0.1:8000/predict"

    with open(temp_path, "rb") as f:
        files = {"file": f}
        form_data = {
            "patient_name": patient_name,
            "patient_age": patient_age,
            "patient_gender": patient_gender
        }
        response = requests.post(url, files=files, data=form_data)

    data = response.json()

    # st.write("API Response:", data)

    if data["success"]:
        result = data["result"]
    else:
        st.error(f"API Error: {data['error']}")
        st.stop()

    # Display results
    st.success("✅ Prediction Complete")

    confidence_percent = result["confidence"] * 100

    st.subheader("🧠 Result")
    st.write(f"**Class:** {result['class_name']}")
    st.write(f"**Confidence:** {confidence_percent:.2f}%")

    if confidence_percent >= 90:
        st.success("🟢 High confidence prediction")
    elif confidence_percent >= 70:
        st.warning("🟡 Moderate confidence prediction")
    else:
        st.error("🔴 Low confidence prediction")

    st.subheader("🔝 Top-2 Predictions")
    for item in result["top_2"]:
        st.write(f"{item['class']} → {item['probability']:.4f}")


    st.subheader("🔥 Grad-CAM Visualization")

    gradcam_path = result["gradcam_path"]

    st.image(gradcam_path, caption="Model Focus Area", use_column_width=True)

    # Download PDF
    pdf_url = result.get("pdf_path")

    if pdf_url and os.path.exists(pdf_url):
        with open(pdf_url, "rb") as f:
            st.download_button(
                label="📄 Download Report",
                data=f,
                file_name=os.path.basename(pdf_url),
                mime="application/pdf"
            )