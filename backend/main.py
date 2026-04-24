from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import re

app = FastAPI()
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # allow frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Load model + vectorizer
model = pickle.load(open("backend/model.pkl", "rb"))
vectorizer = pickle.load(open("backend/vectorizer.pkl", "rb"))


# Request schema
class JobInput(BaseModel):
    text: str


# Preprocessing (same as training)
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@app.get("/")
def home():
    return {"message": "Fake Job Detector API Running"}


@app.post("/predict")
def predict(data: JobInput):
    cleaned = clean_text(data.text)
    vec = vectorizer.transform([cleaned])

    prediction = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0][1]

    return {
        "prediction": "Fake" if prediction == 1 else "Real",
        "confidence": float(prob)
    }