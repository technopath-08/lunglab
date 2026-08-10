from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from datetime import datetime
import uuid


def generate_pdf_report(output_path,
    original_img,
    gradcam_img,
    result,
    patient_name,
    patient_age,
    patient_gender):

    doc = SimpleDocTemplate(output_path, pagesize=A4)
    styles = getSampleStyleSheet()

    content = []

    predicted_class = result["class_name"]
    confidence = result["confidence"] * 100

    # Confidence level
    if confidence >= 90:
        certainty = "High Confidence"
    elif confidence >= 70:
        certainty = "Moderate Confidence"
    else:
        certainty = "Low Confidence"

    # Risk level
    if predicted_class == "normal":
        risk = "Low"
    elif predicted_class == "lung_opacity":
        risk = "Moderate"
    else:
        risk = "High"

    # Class-wise explanation
    if predicted_class == "covid":
        explanation = """
        The chest X-ray shows radiological features suggestive of COVID-19 infection.
        Grad-CAM highlights regions of increased opacity in the lung fields, which may
        correspond to inflammatory involvement commonly associated with viral pneumonia.
        Clinical correlation and RT-PCR confirmation are recommended.
        """

    elif predicted_class == "lung_opacity":
        explanation = """
        The chest X-ray demonstrates areas of lung opacity. Such opacities may indicate
        infection, inflammation, fluid accumulation, or other pulmonary abnormalities.
        The highlighted Grad-CAM regions indicate where the model detected abnormal density.
        Further radiological and clinical evaluation is recommended.
        """

    elif predicted_class == "normal":
        explanation = """
        The chest X-ray appears within normal radiological limits. No major abnormal
        opacities or suspicious pulmonary findings were detected by the model.
        The Grad-CAM image confirms the absence of strongly abnormal focal regions.
        """

    elif predicted_class == "viral_pneumonia":
        explanation = """
        The chest X-ray shows findings suggestive of viral pneumonia.
        Grad-CAM highlights abnormal lung regions that may correspond to diffuse
        infiltrates or inflammatory changes commonly seen in viral respiratory infections.
        Further clinical assessment is advised.
        """

    else:
        explanation = "No detailed explanation available."

    report_id = str(uuid.uuid4())[:8].upper()
    report_time = datetime.now().strftime("%d-%m-%Y %I:%M %p")

    # Title
    content.append(Paragraph("COVID X-ray AI Screening Report", styles['Title']))
    content.append(Spacer(1, 20))

    # Report details
    content.append(Paragraph(f"Report ID: {report_id}", styles['Normal']))
    content.append(Paragraph(f"Generated On: {report_time}", styles['Normal']))
    content.append(Paragraph("Report Type: AI-Assisted Radiology Screening", styles['Normal']))
    content.append(Paragraph("Model Version: CNN-V1", styles['Normal']))
    content.append(Spacer(1, 15))

    # Patient Data
    content.append(Paragraph("Patient Information", styles['Heading2']))
    content.append(Paragraph(f"Patient Name: {patient_name}", styles['Normal']))
    content.append(Paragraph(f"Patient Age: {patient_age}", styles['Normal']))
    content.append(Paragraph(f"Gender: {patient_gender}", styles['Normal']))
    content.append(Spacer(1, 15))

    # Prediction details
    content.append(Paragraph("Prediction Summary", styles['Heading2']))
    content.append(Paragraph(f"Prediction: {predicted_class}", styles['Normal']))
    content.append(Paragraph(f"Confidence Score: {confidence:.2f}%", styles['Normal']))
    content.append(Paragraph(f"Certainty Level: {certainty}", styles['Normal']))
    content.append(Paragraph(f"Risk Level: {risk}", styles['Normal']))
    content.append(Spacer(1, 20))

    # Explanation
    content.append(Paragraph("Medical Interpretation", styles['Heading2']))
    content.append(Paragraph(explanation, styles['Normal']))
    content.append(Spacer(1, 20))

    # Original Image
    content.append(Paragraph("Original Chest X-ray", styles['Heading2']))
    content.append(Image(original_img, width=300, height=200))
    content.append(Spacer(1, 20))

    # GradCAM
    content.append(Paragraph("Grad-CAM Visualization", styles['Heading2']))
    content.append(Image(gradcam_img, width=300, height=200))
    content.append(Spacer(1, 20))

    # Disclaimer
    content.append(Paragraph("Disclaimer", styles['Heading2']))
    content.append(
        Paragraph(
            "This report is generated using an AI-based screening system and should not be used as a substitute for professional medical diagnosis. Final diagnosis should always be confirmed by a qualified radiologist or physician.",
            styles['Normal']
        )
    )

    doc.build(content)