from tensorflow.keras.models import load_model
import numpy as np

model = load_model(r"D:\MCA\4th Sem\Final Year Project\covid-xray-ai-project\saved_models\covid_xray_model.keras")

model.summary()

dummy = np.random.rand(1, 224, 224, 3)
prediction = model.predict(dummy)
print("Prediction:", prediction)
