import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

MODEL_DIR = "models"

# --- PAGE CONFIG ---
st.set_page_config(page_title="Plant Disease Detector", layout="centered")

# --- LOAD MODEL & CLASSES ---
@st.cache_resource
def load_model_and_classes():
    try:
        model = tf.keras.models.load_model(os.path.join(MODEL_DIR, 'best_plant_model.keras'))
        class_names = np.load(os.path.join(MODEL_DIR, 'class_names.npy'))
        return model, class_names
    except (IOError, FileNotFoundError) as e:
        st.error(f"Error loading model or classes: {e}")
        st.info("Please train the model first using train_model.py")
        return None, None

model, class_names = load_model_and_classes()

# --- PREDICTION ---
def predict(image_to_predict):
    img_array = np.array(image_to_predict)
    img_resized = tf.image.resize(img_array, (224, 224))
    img_expanded = tf.expand_dims(img_resized, 0)

    prediction = model.predict(img_expanded)
    score = tf.nn.softmax(prediction[0])
    predicted_class = class_names[np.argmax(score)]
    confidence = 100 * np.max(score)
    return predicted_class, confidence

# --- STREAMLIT UI ---
st.title("🌿 Plant Disease Detector")
st.write("Upload an image of a plant leaf, and the AI will classify its condition.")

uploaded_file = st.file_uploader("Choose a leaf image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None and model is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Uploaded Image', use_column_width=True)

    if st.button('Classify Image'):
        with st.spinner('Analyzing...'):
            predicted_class, confidence = predict(image)
            st.success(f"**Prediction:** {predicted_class}")
            st.info(f"**Confidence:** {confidence:.2f}%")

elif model is None:
    st.warning("⚠️ Model not loaded. Train it first with `train_model.py`.")
