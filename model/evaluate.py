import pickle
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

# Load
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

df = pd.read_csv("dataset.csv")
df.fillna("", inplace=True)

df["text"] = df["description"]

X = vectorizer.transform(df["text"])
y = df["fraudulent"]

pred = model.predict(X)

print("Accuracy:", accuracy_score(y, pred))
print(classification_report(y, pred))