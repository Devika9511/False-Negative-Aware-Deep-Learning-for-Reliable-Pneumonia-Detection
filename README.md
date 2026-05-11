# False Negative Aware Deep Learning for Reliable Pneumonia Detection

## Overview

This project focuses on detecting pneumonia from chest X-ray images using Deep Learning techniques. The system improves reliability by reducing false negative predictions, which are highly critical in medical diagnosis.

The application allows users to upload chest X-ray images and receive predictions indicating whether the patient is affected by pneumonia or not.

---

# Features

- Pneumonia detection using Deep Learning
- Chest X-ray image classification
- User-friendly web interface
- Grad-CAM heatmap visualization
- Reliable prediction system
- False negative aware approach
- Image upload and instant prediction

---

# Technologies Used

## Frontend
- HTML
- CSS
- JavaScript
- React

## Backend
- Python
- Flask

## Deep Learning
- TensorFlow
- Keras
- CNN (Convolutional Neural Network)

## Other Tools
- NumPy
- Pandas
- OpenCV
- Matplotlib

---

# Project Screenshots

## Home Page

![Home Page](images/homepage.png)

---

## X-ray Upload Section

![Upload Section](images/upload-xray.png)

---

## Normal Prediction Result

![Normal Result](images/normal-result.png)

---

## Pneumonia Detection Result

![Pneumonia Result](images/pneumonia-result.png)

---

# Project Structure

```bash
Major_project_app/
│
├── backend/
├── frontend/
├── images/
│   ├── homepage.png
│   ├── upload-xray.png
│   ├── normal-result.png
│   └── pneumonia-result.png
│
├── models/
├── dataset/
├── app.py
├── requirements.txt
└── README.md
```

---

# Dataset

The model is trained using chest X-ray datasets containing:

- Normal chest X-ray images
- Pneumonia affected chest X-ray images

The dataset is preprocessed and used for training and testing the CNN model.

---

# Working of the Project

1. User uploads a chest X-ray image
2. The image is preprocessed
3. The trained CNN model analyzes the image
4. The system predicts:
   - Normal
   - Pneumonia
5. Grad-CAM heatmap visualization is generated
6. Prediction result is displayed on screen

---

# Deep Learning Model

The project uses a Convolutional Neural Network (CNN) for image classification.

## CNN Workflow

- Convolution Layer
- Activation Function (ReLU)
- Pooling Layer
- Flatten Layer
- Fully Connected Layer
- Output Layer

The model is trained to identify pneumonia patterns from chest X-ray images.

---

# Installation

## Clone Repository

```bash
git clone https://github.com/Devika9511/False-Negative-Aware-Deep-Learning-for-Reliable-Pneumonia-Detection.git
```

## Navigate to Project Folder

```bash
cd False-Negative-Aware-Deep-Learning-for-Reliable-Pneumonia-Detection
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Run the Project

```bash
python app.py
```

After running, open:

```bash
http://127.0.0.1:5000
```

---

# Output

The system predicts whether the uploaded chest X-ray image contains:

- Pneumonia
- Normal Condition

along with Grad-CAM visualization.

---

# Applications

- Healthcare diagnosis support
- Hospitals and clinics
- Medical image analysis
- AI-based healthcare systems

---

# Advantages

- Faster diagnosis
- Reduced manual effort
- Improved prediction accuracy
- Early disease detection
- Reliable medical assistance

---




# Conclusion

This project demonstrates the use of Deep Learning in healthcare for pneumonia detection using chest X-ray images. The false negative aware approach improves reliability and helps provide more accurate medical predictions.



