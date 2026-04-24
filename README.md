# 🧾 Fake Job Posting Detector

## 🚀 Overview

The Fake Job Posting Detector is a machine learning-based web application that identifies whether a job listing is real or fraudulent. It helps protect students and job seekers from scams by analyzing job descriptions using Natural Language Processing (NLP).

---

## 🎯 Problem Statement

Many job portals contain fake listings that:

* Ask for registration or training fees
* Provide unrealistic salaries
* Collect sensitive personal information

This system classifies job postings as **Real** or **Fake** using an NLP model.

---

## 🧠 Features

* 🔍 Analyze job descriptions in real-time
* 🤖 Machine Learning model (TF-IDF + Logistic Regression)
* 📊 Confidence score for predictions
* ⚡ FastAPI backend for quick inference
* 🎨 React frontend for user interaction

---

## 🏗️ Tech Stack

### 🔹 Backend

* Python
* FastAPI

### 🔹 Machine Learning

* Scikit-learn
* TF-IDF Vectorization
* Logistic Regression

### 🔹 Frontend

* React.js

---

## 📊 Dataset

* Kaggle: Real or Fake Job Postings Dataset
* Contains ~18,000 job listings
* Target column: `fraudulent`

---

## 📂 Project Structure

```
fake-job-detector/
│
├── backend/
│   ├── main.py
│   ├── model.pkl
│   ├── vectorizer.pkl
│
├── model/
│   ├── train.py
│   ├── evaluate.py
│   └── dataset.csv
│
├── frontend/
│   ├── src/
│   └── App.js
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation & Setup

### 1️⃣ Clone Repository

```bash
git clone https://github.com/your-username/fake-job-detector.git
cd fake-job-detector
```

### 2️⃣ Backend Setup

```bash
pip install -r requirements.txt
uvicorn backend.main:app --reload
```

API will run on:
http://127.0.0.1:8000

---

### 3️⃣ Frontend Setup

```bash
cd frontend
npm install
npm start
```

Frontend runs on:
http://localhost:3000

---

## 🧪 How It Works

1. User pastes job description
2. Text is preprocessed (cleaning, normalization)
3. TF-IDF converts text into numerical features
4. Logistic Regression model predicts:

   * Real ✅
   * Fake ❌
5. Result with confidence score is displayed

---

## 📈 Model Performance

* Accuracy: ~95%+
* Handles class imbalance using `class_weight="balanced"`
* Uses bi-grams for better context understanding

---

## ⚠️ Limitations

* May struggle with very short descriptions
* Dataset imbalance can affect recall
* Limited contextual understanding compared to deep learning models

---

## 🚀 Future Improvements

* 🔥 BERT-based model for better accuracy
* 📊 Explainable AI (SHAP/LIME)
* 🌐 Chrome extension for job sites
* 🌍 Multi-language support (Hindi/Marathi)

---

## 👨‍💻 Author

Swarda Naik
(SwardaNaik31)
