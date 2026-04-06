import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from PIL import Image

# Load model
model = load_model("age_gender_model.h5", compile=False)
IMG_SIZE = 128

st.title("Age & Gender Prediction App 👨‍💻")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    img = np.array(image)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.reshape(img, (1, IMG_SIZE, IMG_SIZE, 3))

    pred_gender, pred_age = model.predict(img)

    gender = "Female" if pred_gender[0][0] > 0.5 else "Male"
    age = int(pred_age[0][0])

    st.success(f"Predicted Age: {age}")
    st.success(f"Predicted Gender: {gender}")