import base64
from pathlib import Path

import streamlit as st
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image

@st.cache_resource(show_spinner="Loading the model...")
def get_model():
    """Load the model once and share it between all visitors."""
    return load_model('cotton_disease_model.h5', compile=False)


model = get_model()

IMAGES = Path(__file__).parent / 'images'


def as_url(name):
    """A drawing as a link that can be used inside the page."""
    return "data:image/svg+xml;base64," + base64.b64encode((IMAGES / name).read_bytes()).decode()



class_info = {
    'Aphids': {
        'treatment': 'To control aphids,'
        ' you can use insecticidal soaps such as Safer Brand Insect Killing Soap or a neem oil solution like that from Garden Safe. For a biological control approach, introduce beneficial insects like ladybugs and lacewings, which are natural predators of aphids.',
        'image': str(IMAGES / 'aphids.jpg')
    },
    'Army worm': {
        'treatment': 'For armyworm infestations, apply a product containing Bacillus thuringiensis (Bt), such as Monterey B.t. Biological Insecticide. Alternatively, you can use a pyrethrin-based insecticide like Bonide Pyrethrin Garden Insect Spray. For smaller infestations, handpicking the worms off the plants is also effective.',
        'image': str(IMAGES / 'army-worm.jpg')
    },
    'Bacterial Blight': {
        'treatment': 'Bacterial blight is best managed through preventative measures. Use certified disease-free seeds and practice crop rotation. If the disease is present, a copper-based bactericide such as Bonide Copper Fungicide can help slow its spread.',
        'image': str(IMAGES / 'bacterial-blight.jpg')
    },
    'Healthy': {
        'treatment': 'Your plant appears to be in excellent health. Continue to provide it with proper watering, adequate sunlight, and a balanced fertilizer to maintain its vigor.',
        'image': str(IMAGES / 'healthy.jpg')
    },
    'Powdery Mildew': {
        'treatment': 'To treat powdery mildew, apply a fungicide containing sulfur, such as Bonide Sulfur Plant Fungicide, or one with potassium bicarbonate, like Monterey Bi-Carb Fungicide. A homemade remedy of one part milk to ten parts water can also be effective when sprayed on the leaves.',
        'image': str(IMAGES / 'powdery-mildew.jpg')
    },
    'Target Spot': {
        'treatment': 'Control target spot by applying a fungicide containing chlorothalonil, such as Bonide Fung-onil Fungicide, or one with myclobutanil, like Spectracide Immunox Multi-Purpose Fungicide. It is also important to remove and destroy infected leaves to prevent the disease from spreading.',
        'image': str(IMAGES / 'target-spot.jpg')
    }
}

# Own drawing for the sidebar
COTTON_IMAGE_URL = as_url("cotton-plant.svg")
st.markdown(
    """
    <style>
    /* Full page background color */
    .stApp {
        background-color: #f5f5dc; /* Light brown or any hex code */
    }
    
     .block-container {
        background-color: #f5f5dc;
    }
    </style>
    """,
    unsafe_allow_html=True
)
# Custom CSS for styling
st.markdown(
    f"""
    <style>
  
    [data-testid="stSidebar"] > div:first-child {{
        background: linear-gradient(rgba(178, 224, 193, 0.84), rgba(178, 224, 193, 0.84)),
                    url("{COTTON_IMAGE_URL}");
        background-size: cover;
        background-repeat: no-repeat;
        background-position: center;
    }}
    .stButton > button {{
        color: white;
        background-color: #2E8B57;
        border-radius: 12px;
        font-size: 18px;
        transition: 0.3s ease;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }}
    .stButton > button:hover {{
        background-color: #45a049;
        transform: scale(1.05);
    }}
    class_info {{
        font-family: "Segoe UI", sans-serif;
        color: #333;
        font-size: 16px;
        line-height: 1.6;
        padding: 20px;
        border-radius: 20px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        background-color: #e8f5e9;
    }}
    # .treatment-card {{
    #     background-color: #ffffffee;
    #     padding: 1rem;
    #     border-radius: 10px;
    #     box-shadow: 0 3px 10px rgba(0,0,0,0.15);
    #     margin-top: 1rem;
    #     background-image: ("D:\OneDrive\Documents\CAI.course\deeplearning\ccoton\gardenimg.jpg");
    #     background-size: cover;
    #     background-repeat: no-repeat;
    #     background-position: center;
    #     color: #333;
    #     font-family: "Segoe UI", sans-serif;
    # }}
    </style>
    """,
    unsafe_allow_html=True
)
logo_url1 = as_url("logo.svg")
st.markdown(
    f"""
    <div style="display: flex; align-items: center; gap: 12px;">
        <img src="{logo_url1}" alt="logo" width="48" height="48">
        <h1 style="margin: 0; font-family:'Brush Script MT'; color: green; font-size:63px">Cotton Disease Classifier</h1>
    </div>
    """,
    unsafe_allow_html=True
)


with st.expander("📘 How to Use This App"):
    st.markdown("""
        <div style='font-family: "Segoe UI", sans-serif; font-size: 16px; line-height: 1.6; color: #333; padding: 20px; border-radius: 20px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); background-color: #e8f5e9;'>
        <h4 style='font-size:23px; font-family:"Arial Black"; '>Follow these steps to get started:</h4>
        <ol>
            <li>Choose <b>Upload an image</b> or <b>Use webcam</b> from the sidebar.</li>
            <li>Upload or capture a clear image of a cotton leaf or stem.</li>
            <li>Click <b>🔍 Predict</b> to detect the disease.</li>
            <li>You'll see a prediction, confidence score, and treatment advice.</li>
        </ol>

        <hr style="margin-top: 10px; margin-bottom: 10px;">

        <b style='font-size: 20px; font-family: "Lucida Handwriting";'>🦠 Currently Supported Cotton Plant Conditions: (پہچانی جانے والی بیماریاں )</b>

        <ul style="list-style-type: none; padding-left: 0;">
            <li style="padding: 4px 0;">🌿 <b>Aphids – افڈز</b></li>
            <li style="padding: 4px 0;">🐛 <b>Army Worm – آرمی کیڑا</b></li>
            <li style="padding: 4px 0;">🦠 <b>Bacterial Blight – بیکٹیریل جھلساؤ</b></li>
            <li style="padding: 4px 0;">🌼 <b>Healthy – صحت مند</b></li>
            <li style="padding: 4px 0;">🍃 <b>Powdery Mildew سفوفی پھپھوند</b></li>
            <li style="padding: 4px 0;">🎯 <b>Target Spot – نشانی دھبہ<b></li>
        </ul>

        </div>
    """, unsafe_allow_html=True)


# Sidebar option
# st.sidebar.image( "D:\OneDrive\Documents\CAI.course\deeplearning\ccoton\gardenimg.jpg", use_container_width=True)

option = st.sidebar.radio("📸 Choose an option:", ("Upload an image", "Use webcam"))
st.sidebar.markdown(
    """<div style="font-size: 14px; color: #17332b; margin-top: 24px;">Example photos:
    <a style="color: #17332b;" href="https://universe.roboflow.com/apisinaturalist11/cotton-taeon" target="_blank">Cotton dataset</a>
    by apisinaturalist11, <a style="color: #17332b;" href="https://creativecommons.org/licenses/by/4.0/" target="_blank">CC BY 4.0</a>,
    cropped.</div>""",
    unsafe_allow_html=True,
)
# Upload image option

# Prediction function
def predict(image_path):
    # img = image.load_img(image_path, target_size=(224, 224))
    img = Image.open(image_path).convert('RGB')
    img = img.resize((224, 224))
    # img_array = image.img_to_array(img)

    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    prediction = model.predict(img_array)
    predicted_class_index = np.argmax(prediction[0])
    predicted_class_name = list(class_info.keys())[predicted_class_index]
    confidence = np.max(prediction[0])
    return predicted_class_name, confidence

# Image Upload Workflow
if option == "Upload an image":
    uploaded_file = st.file_uploader("📤 Upload an image (jpg/jpeg/jfif)", type=["jpg", "jpeg", "jfif"])
    if uploaded_file is not None:
        st.image(uploaded_file, caption='🖼️ Uploaded Image', use_container_width=True)

        if st.button('🔍 Predict'):
            class_name, conf = predict(uploaded_file)

            col1, col2 = st.columns([2, 1])
            with col1:
                st.markdown(f"<h4 style='color:red;'>✅ Prediction: <b>{class_name}</b></h4>", unsafe_allow_html=True)
                st.progress(int(conf * 100))
                st.markdown("<div class='treatment-card'>", unsafe_allow_html=True)
                # st.subheader("🩺 Treatment Advice")
                st.markdown("<h4 style='color:#2E8B57;'>🩺 Treatment Advice</h4>", unsafe_allow_html=True)
                st.write(class_info[class_name]['treatment'])
                st.markdown("</div>", unsafe_allow_html=True)
            with col2:
                st.image(class_info[class_name]['image'], caption=f"{class_name}", use_container_width=True)

# Webcam Capture Workflow
elif option == "Use webcam":
    img_file_buffer = st.camera_input("📷 Take a picture")
    if img_file_buffer is not None:
        img = Image.open(img_file_buffer)
        st.image(img, caption='🖼️ Captured Image', use_container_width=True)

        if st.button('🔍 Predict'):
            class_name, conf = predict(img_file_buffer)

            col1, col2 = st.columns([2, 1])
            with col1:
                st.markdown(f"<h4 style='color:#2E8B57;'>✅ Prediction: <b>{class_name}</b></h4>", unsafe_allow_html=True)
                st.progress(int(conf * 100))
                st.subheader("🩺 Treatment Advice")
                st.write(class_info[class_name]['treatment'])
                st.markdown("</div>", unsafe_allow_html=True)
                
            with col2:
                st.image(class_info[class_name]['image'], caption=f"{class_name}", use_container_width=True)
