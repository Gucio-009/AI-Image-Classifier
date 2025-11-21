import cv2
import numpy as np
import streamlit as st
from keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions
)
from PIL import Image


def load_model():
    # Load MobileNetV2 model with pre-trained ImageNet weights
    model = MobileNetV2(weights="imagenet")
    return model


def preprocess_image(image):
    # Convert PIL image to NumPy array
    img = np.array(image)
    # Resize image to 224x224 (required input size for MobileNetV2)
    img = cv2.resize(img, (224, 224))
    # Apply model-specific preprocessing
    img = preprocess_input(img)
    # Expand dimensions to match model input shape (1, 224, 224, 3)
    img = np.expand_dims(img, axis=0)
    return img


def classify_image(model, image):
    try:
        # Prepare the image for model prediction
        processed_image = preprocess_image(image)
        # Get raw predictions from the model
        predictions = model.predict(processed_image)
        # Decode predictions into human-readable labels
        decoded_predictions = decode_predictions(predictions, top=3)[0]

        return decoded_predictions
    except Exception as e:
        # Display any errors related to prediction
        st.error(f"Error classifying image: {str(e)}")
        return None


def main():
    # Configure the Streamlit page layout and title
    st.set_page_config(page_title="AI Image Classifier", page_icon="🖼️", layout="centered")

    # Main page heading
    st.title("AI Image Classifier")
    st.write("Upload an image and let AI tell you what is in it!")

    @st.cache_resource
    def load_cached_model():
        # Load the model only once and reuse it thanks to caching
        return load_model()

    # Load (cached) AI model
    model = load_cached_model()

    # File uploader allowing users to upload images
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png"])

    if uploaded_file is not None:
        # Display the uploaded image
        image = st.image(
            uploaded_file, caption="Uploaded Image", use_container_width=True
        )

        # Start prediction when button is pressed
        btn = st.button("Classify Image")

        if btn:
            # Show spinner while processing the image
            with st.spinner("Analyzing Image..."):
                # Open image again using PIL for prediction
                image = Image.open(uploaded_file)
                # Perform AI prediction
                predictions = classify_image(model, image)

                if predictions:
                    # Display top predictions
                    st.subheader("Predictions")
                    for _, label, score in predictions:
                        # Output label and confidence score
                        st.write(f"**{label}**: {score:.2%}")


# Run the app
if __name__ == "__main__":
    main()
