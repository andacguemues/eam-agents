from fastapi import FastAPI
from pydantic import BaseModel
import csv
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

app = FastAPI(title="Demand Router")

DATA_PATH = Path(__file__).resolve().parent / "data" / "tickets.csv"

vectorizer = None
model = None
labels = None
teams = None

class RouteRequest(BaseModel):
    title: str
    description: str

def load_training_data():
    texts = []
    y_label = []
    y_team = []
    with DATA_PATH.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            text = f"{row['title']} {row['description']}".strip()
            texts.append(text)
            y_label.append(row["label"])
            y_team.append(row["target_team"])
    return texts, y_label, y_team

def train():
    global vectorizer, model, labels, teams
    texts, y_label, y_team = load_training_data()

    vectorizer = TfidfVectorizer(stop_words="english")
    X = vectorizer.fit_transform(texts)

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y_label)

    label_to_team = {}
    for lab, tm in zip(y_label, y_team):
        label_to_team[lab] = tm

    labels = sorted(set(y_label))
    teams = label_to_team

@app.on_event("startup")
def on_startup():
    train()

@app.get("/health")
def health():
    return {"status": "ok", "trained": model is not None}

@app.post("/route")
def route(req: RouteRequest):
    text = f"{req.title} {req.description}".strip()
    X = vectorizer.transform([text])

    probs = model.predict_proba(X)[0]
    best_idx = int(probs.argmax())
    pred_label = model.classes_[best_idx]
    confidence = float(probs[best_idx])

    needs_review = confidence < 0.60
    target_team = "EAM Triage" if needs_review else teams.get(pred_label, "EAM")

    return {
        "category": pred_label,
        "target_team": target_team,
        "confidence": round(confidence, 3),
        "needs_human_review": needs_review
    }

@app.post("/train")
def retrain():
    train()
    return {"status": "retrained"}
