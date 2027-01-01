
from pathlib import Path
import json

import numpy as np
import streamlit as st
import tensorflow as tf

from PIL import Image, ImageOps


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

# app.py is located in the repository root.
PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_DIR = PROJECT_ROOT / "models"
METADATA_PATH = MODEL_DIR / "model_metadata.json"


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="wide"
)


# --------------------------------------------------
# LOAD MODEL METADATA
# --------------------------------------------------

@st.cache_data
def load_metadata():

    if not METADATA_PATH.is_file():

        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_PATH}\n"
            f"Expected location: {MODEL_DIR}"
        )

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    required_keys = ["selected_model", "class_names"]

    for key in required_keys:

        if key not in metadata:

            raise ValueError(
                f"Missing '{key}' in model_metadata.json"
            )

    if not isinstance(metadata["class_names"], list):

        raise ValueError(
            "class_names must be a list."
        )

    if not metadata["class_names"]:

        raise ValueError(
            "class_names cannot be empty."
        )

    return metadata


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    metadata = load_metadata()

    selected_model = metadata["selected_model"]

    if not isinstance(selected_model, str):

        raise ValueError(
            "selected_model must be a string."
        )

    model_path = MODEL_DIR / f"{selected_model}.keras"

    # Prevent invalid paths in metadata
    if model_path.parent != MODEL_DIR:

        raise ValueError(
            "Invalid model filename in metadata."
        )

    if not model_path.is_file():

        raise FileNotFoundError(
            f"Trained model not found: {model_path}"
        )

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    return model


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_image(image):

    image = ImageOps.exif_transpose(image)

    image = image.convert("RGB")

    image = image.resize(
        (96, 96),
        Image.Resampling.LANCZOS
    )

    image_array = np.asarray(
        image,
        dtype=np.uint8
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

def predict_disease(model, image, metadata):

    processed_image = preprocess_image(image)

    predictions = model(
        processed_image,
        training=False
    ).numpy()[0]

    class_names = metadata["class_names"]

    if len(predictions) != len(class_names):

        raise ValueError(
            "Model output does not match class metadata."
        )

    predicted_index = int(np.argmax(predictions))

    predicted_class = class_names[predicted_index]

    confidence = float(predictions[predicted_index])

    return predicted_class, confidence, predictions


# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------

st.title("🌿 Plant Disease Detection System")

st.markdown(
    """
    ### AI-powered Potato Leaf Classification

    Upload a potato leaf image to classify it into
    Early Blight, Healthy or Late Blight using a
    trained MobileNetV2 deep learning model.
    """
)

st.divider()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("About the Project")

    st.write(
        """
        This application uses a fine-tuned
        MobileNetV2 model trained on original
        PlantVillage potato leaf images.
        """
    )

    st.subheader("Model Details")

    st.write("Architecture: MobileNetV2")
    st.write("Input size: 96 × 96 RGB")
    st.write("Classes: 3")
    st.write("Framework: TensorFlow / Keras")

    st.divider()

    st.markdown(
        "[View GitHub Repository]"
        "(https://github.com/sankethks27/plant-disease-detection)"
    )


# --------------------------------------------------
# LOAD MODEL SAFELY
# --------------------------------------------------

try:

    with st.spinner("Loading trained model..."):

        metadata = load_metadata()

        model = load_model()

except Exception as error:

    st.error(
        "Unable to load the trained model."
    )

    st.exception(error)

    st.stop()


# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

st.subheader("Model Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Test Accuracy", "96.03%")

col2.metric("Macro F1 Score", "91.62%")

col3.metric("Healthy Recall", "100%")

col4.metric("Test Images", "428")

st.caption(
    "Previously recorded held-out test results. "
    "These are research benchmark metrics, not "
    "guarantees of real-world field performance."
)

st.divider()


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

st.subheader("Upload Potato Leaf Image")

uploaded_file = st.file_uploader(
    "Choose a leaf photograph",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file)

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Uploaded Image")

            st.image(
                image,
                caption="Uploaded potato leaf",
                use_container_width=True
            )

        with col2:

            st.subheader("Prediction")

            if st.button(
                "🔍 Detect Plant Disease",
                type="primary",
                use_container_width=True
            ):

                with st.spinner(
                    "Analyzing leaf image..."
                ):

                    predicted_class, confidence, scores = (
                        predict_disease(
                            model,
                            image,
                            metadata
                        )
                    )

                st.success(
                    f"Predicted Class: {predicted_class}"
                )

                st.metric(
                    "Model Confidence Score",
                    f"{confidence * 100:.2f}%"
                )

                st.subheader(
                    "Class-wise Prediction Scores"
                )

                class_names = metadata["class_names"]

                for name, score in zip(
                    class_names,
                    scores
                ):

                    st.write(
                        f"**{name}: {score * 100:.2f}%**"
                    )

                    st.progress(
                        float(np.clip(score, 0, 1))
                    )

                st.info(
                    "These are model softmax scores, "
                    "not validated probabilities of a "
                    "field diagnosis."
                )

                st.divider()

                st.warning(
                    """
                    Research demonstration only.

                    This model was evaluated on controlled
                    PlantVillage potato leaf images. It has
                    not been validated for real-world farm
                    diagnosis or treatment decisions.

                    Consult a qualified plant health expert
                    for actual crop problems.
                    """
                )

    except Exception as error:

        st.error(
            f"Unable to process the uploaded image: {error}"
        )


else:

    st.info(
        "Upload a JPG, JPEG or PNG potato leaf image "
        "to begin classification."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    **Developed by Sanketh KS**

    Data Science Portfolio | Project 19

    Python · TensorFlow · CNN · MobileNetV2 · Streamlit
    """
)
