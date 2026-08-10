from tensorflow.keras.models import load_model

model = load_model(r"D:\MCA\4th Sem\Final Year Project\covid-xray-ai-project\saved_models\covid_xray_model.h5")

model.save(r"D:\MCA\4th Sem\Final Year Project\covid-xray-ai-project\saved_models\covid_xray_model.keras")

print("✅ Converted successfully")