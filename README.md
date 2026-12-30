# 🌿 Cotton Disease Classifier

**[Try it live](https://cotton-disease-classifier.streamlit.app)** (if the app is asleep, press the button to wake it and wait a moment)

An AI-powered web application that classifies diseases in cotton plants using deep learning. Users can upload an image or capture one via webcam to instantly identify the disease and receive treatment recommendations.

## 🚀 Features

📸 Upload cotton leaf/stem images <br>
📷 Real-time webcam capture <br>
🤖 Deep Learning-based classification (VGG16 transfer learning) <br>
📊 Prediction confidence score <br> 
🩺 Treatment suggestions for each disease <br>
🎨 Clean and interactive UI built with Streamlit <br>
🌍 Bilingual support (English + Urdu disease names) <br>

## 🧠 Supported Disease Classes

The model can classify the following cotton plant conditions:

🌿 Aphids (افڈز) <br>  
🐛 Army Worm (آرمی کیڑا) <br> 
🦠 Bacterial Blight (بیکٹیریل جھلساؤ) <br> 
🍃 Powdery Mildew (سفوفی پھپھوند) <br> 
🎯 Target Spot (نشانی دھبہ)<br> 
🌼 Healthy Plant <br>

## 📊 Results

The model was tested with 5-fold cross-validation on 3,016 pictures. All copies of a photo stay in the same fold, so every picture is tested by a model that has never seen that photo.

**Accuracy: 83.7%** (95% range 80.5% to 86.5%) | **Macro F1: 0.81**

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Healthy | 0.92 | 0.95 | 0.93 |
| Powdery Mildew | 0.90 | 0.84 | 0.87 |
| Army Worm | 0.87 | 0.85 | 0.86 |
| Aphids | 0.78 | 0.82 | 0.80 |
| Bacterial Blight | 0.84 | 0.76 | 0.80 |
| Target Spot | 0.52 | 0.68 | 0.59 |

![Confusion matrix](confusion_matrix.png)

### Limits
- Target Spot is the weakest class because it has the fewest pictures.
 Ask an agriculture expert before treating a crop.

## ▶️ How to Run

Use Python 3.11 or 3.12. Keep the versions in `requirements.txt`: with TensorFlow 2.22.1 on Windows, the prediction can get stuck.

```
pip install -r requirements.txt
streamlit run app2.py
```

To train again, open `cotton_fair_evaluation.ipynb` in Google Colab with a GPU and put `Cotton.v2i.folder.zip` from the dataset page in your Google Drive.

## 🏗️ Project Structure

```
cotton-disease-classification/
│
├── app2.py                        # Streamlit web application
├── cotton_fair_evaluation.ipynb   # Training and fair evaluation
├── cotton_disease_model.h5        # Trained model used by the app
├── images/                        # Example photos and drawings
├── confusion_matrix.png           # Results chart
├── cotton.ipynb                   # First version of the training notebook
├── requirements.txt               # Dependencies
└── README.md                      # Project documentation
```

## 📁 Dataset

[Cotton by apisinaturalist11 on Roboflow](https://universe.roboflow.com/apisinaturalist11/cotton-taeon), licensed under CC BY 4.0. The example photos in `images/` come from this dataset and were cropped. The two drawings were made for this app.

<img width="1983" height="793" alt="gthubimg" src="https://github.com/user-attachments/assets/89d0d2a3-68e0-4f81-b1d2-4a3f92094610" />

