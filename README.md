# 🔬 AI Visual Surface Fault Detector

> An AI-powered Computer Vision application for automated industrial surface defect detection using **Histogram of Oriented Gradients (HOG)** and **Support Vector Machine (SVM)**.

---

## 📖 Project Overview

Quality inspection is one of the most important stages in modern manufacturing. Traditional manual inspection is time-consuming, inconsistent, and prone to human error.

This project leverages **Computer Vision** and **Machine Learning** to automate surface defect detection from industrial images. Users can upload an image through a Streamlit web application, where the image undergoes preprocessing, HOG feature extraction, and SVM-based classification to identify the defect type.

---

## ✨ Features

- 📤 Upload industrial surface images
- 🖼️ Image preprocessing pipeline
- ⚫ Grayscale conversion
- 📊 HOG feature extraction
- 🤖 Surface defect prediction using SVM
- 🎯 Prediction confidence score
- 📈 Interactive research dashboard
- 📚 Traditional vs AI comparison
- 🏭 Industrial applications
- 📊 Performance visualization

---

## 🧠 Machine Learning Workflow

```text
Upload Image
      │
      ▼
Grayscale Conversion
      │
      ▼
Resize (128 × 128)
      │
      ▼
HOG Feature Extraction
      │
      ▼
Support Vector Machine (SVM)
      │
      ▼
Predicted Surface Defect
```

---

## 🛠️ Tech Stack

| Category | Technologies |
|----------|--------------|
| Programming | Python |
| Machine Learning | Scikit-Learn |
| Computer Vision | OpenCV, scikit-image |
| Web App | Streamlit |
| Data Analysis | NumPy, Pandas |
| Visualization | Plotly |

---

## 📊 Model Performance

| Metric | Score |
|---------|------:|
| Accuracy | **84.70%** |
| Precision | **84.87%** |
| Recall | **84.70%** |
| F1 Score | **84.25%** |

---

## 📸 Application Screenshots

### Home Page

![Home](screenshots/home.png)

---

### Prediction Result

![Prediction](screenshots/prediction(1).png)
![Prediction](screenshots/prediction(2).png)

---
### Research Dashboard

![Research](screenshots/research.png)

---

## 📂 Project Structure

```text
AI-Visual-Surface-Fault-Detector/
│
├── app.py
├── surface_fault_model.pkl
├── label_encoder.pkl
├── requirements.txt
├── README.md
├── .gitignore
├── screenshots/
├── sample_images/
└── AI_visual_surface_fault_detector.ipynb
```
---

## 🚀 Future Improvements

- CNN-based defect classification
- YOLO object detection
- Live webcam inspection
- Cloud deployment
- Industrial IoT integration
- Explainable AI visualizations

---
## 👩‍💻 Developer

**Akanshha Sonowal**

B.Tech – Industrial & Production Engineering  
National Institute of Technology Jalandhar

⭐ If you found this project interesting, consider giving it a star!