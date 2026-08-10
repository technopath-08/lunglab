from fastapi import FastAPI, UploadFile, File, Form
import shutil
import os
import cv2
import sys
import tempfile
import requests
from utils.pdf_generator import generate_pdf_report
from models.gradcam import generate_gradcam

# Add root path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import your prediction function
from models.predict import predict_image, load_latest_model, load_class_labels

app = FastAPI()

# Load model once (important ⚡)
model = load_latest_model()
class_names = load_class_labels()

@app.get("/")
def home():
    return {"message": "COVID X-ray AI API Running"}

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    patient_name: str = Form("Unknown"),
    patient_age: int = Form(0),
    patient_gender: str = Form("Unknown")
):
    
    try:
        # Save temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
            shutil.copyfileobj(file.file, tmp)
            temp_path = tmp.name

        # Run prediction directly using model
        result = predict_image(temp_path, model, class_names)

        # Generate Grad-CAM
        gradcam_img = generate_gradcam(temp_path, model, class_names)

        # Save temp gradcam image
        gradcam_path = temp_path.replace(".png", "_gradcam.png")

        cv2.imwrite(gradcam_path, gradcam_img)

        result["gradcam_path"] = gradcam_path

        # Generate PDF report
        from datetime import datetime

        os.makedirs("reports", exist_ok=True)

        safe_name = patient_name.strip().replace(" ", "_")
        current_date = datetime.now().strftime("%d-%m-%Y")
        pdf_filename = f"{safe_name}_{current_date}_PredRep.pdf"
        pdf_path = os.path.join("reports", pdf_filename)

        generate_pdf_report(
            pdf_path,
            temp_path,
            gradcam_path,
            result,
            patient_name,
            patient_age,
            patient_gender
        )

        result["pdf_path"] = pdf_path

        return {
            "success": True,
            "result": result
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }
    
