from fastapi import FastAPI
from pydantic import BaseModel
import csv
from pathlib import Path

# ------------------------------------------------------------
# Klassische ML-Komponenten (NLP → Feature-Raum → Klassifikation)
# ------------------------------------------------------------
# - TF-IDF: wandelt Text in numerische Feature-Vektoren um
# - Logistic Regression: lernt eine Klassifikation (Kategorie/Label) aus Beispielen
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# ------------------------------------------------------------
# Service-Metadaten
# ------------------------------------------------------------
app = FastAPI(title="Demand Router")

# ------------------------------------------------------------
# Datenpfad: Trainingsdaten für den PoC (synthetische Tickets)
# ------------------------------------------------------------
# Erwartet: services/demand-router/data/tickets.csv
# mit Spalten: title, description, label, target_team (u. a.)
DATA_PATH = Path(__file__).resolve().parent / "data" / "tickets.csv"

# ------------------------------------------------------------
# Globale Modell-Objekte (PoC: im RAM gehalten)
# ------------------------------------------------------------
vectorizer = None  # TF-IDF Vektorisierer (Text → Vektor)
model = None       # Klassifikationsmodell (Logistic Regression)
labels = None      # Menge der Labels (nur zur Info/Debug)
teams = None       # Mapping: label -> target_team (aus Trainingsdaten abgeleitet)

# ============================================================
# Request Schema für /route
# ============================================================
class RouteRequest(BaseModel):
    """
    Eingabe für die Inference:
    - title: Ticket-Titel
    - description: Ticket-Beschreibung
    """
    title: str
    description: str

# ============================================================
# Trainingsdaten laden
# ============================================================
def load_training_data():
    """
    Liest tickets.csv und bereitet Trainingsdaten auf:
    - texts: kombinierter Text aus Titel + Beschreibung
    - y_label: Zielvariable für die Klassifikation (Kategorie)
    - y_team: Ziel-Team aus den Trainingsdaten (für spätere Ableitung)
    """
    texts = []
    y_label = []
    y_team = []

    # CSV einlesen (DictReader liefert pro Zeile ein Dict)
    with DATA_PATH.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Feature-Text = title + description (einfach & PoC-tauglich)
            text = f"{row['title']} {row['description']}".strip()
            texts.append(text)

            # Label für ML-Modell (Kategorie)
            y_label.append(row["label"])

            # Ziel-Team (nicht als Modellziel, sondern als Mapping)
            y_team.append(row["target_team"])

    return texts, y_label, y_team

# ============================================================
# Training: TF-IDF + Logistic Regression
# ============================================================
def train():
    """
    Trainiert das ML-Modell:
    1) Trainingsdaten laden
    2) TF-IDF Vektorisierung (Text → Features)
    3) Logistic Regression trainieren (Features → Label)
    4) label->team Mapping aus Trainingsdaten bauen (PoC simplifiziert)
    """
    global vectorizer, model, labels, teams

    # (1) Daten laden
    texts, y_label, y_team = load_training_data()

    # (2) TF-IDF: Text in Vektoren transformieren
    # stop_words="english" entfernt häufige Wörter, die wenig Signal tragen
    vectorizer = TfidfVectorizer(stop_words="english")
    X = vectorizer.fit_transform(texts)

    # (3) Modell trainieren
    # max_iter=1000 sorgt dafür, dass die Optimierung sauber konvergiert
    model = LogisticRegression(max_iter=1000)
    model.fit(X, y_label)

    # (4) Team-Ableitung als Mapping:
    # Für jedes Label merken wir uns das Team aus den Trainingsdaten.
    # PoC-Logik: stabil genug, weil Labels im Datensatz eindeutig geroutet werden.
    label_to_team = {}
    for lab, tm in zip(y_label, y_team):
        label_to_team[lab] = tm

    # Optional: Label-Liste für Debug/Transparenz
    labels = sorted(set(y_label))

    # Mapping speichern (für /route)
    teams = label_to_team

# ============================================================
# Startup Hook: Modell beim Start trainieren
# ============================================================
@app.on_event("startup")
def on_startup():
    """
    PoC-Komfort: Beim Start des Containers/Pods wird das Modell direkt trainiert,
    damit /route ohne manuelles Training funktioniert.
    """
    train()

# ============================================================
# Health Endpoint: Status + ob Modell bereit ist
# ============================================================
@app.get("/health")
def health():
    """
    Prüft, ob der Service läuft und ob das Modell trainiert wurde.
    """
    return {"status": "ok", "trained": model is not None}

# ============================================================
# Inference Endpoint: Ticket routen
# ============================================================
@app.post("/route")
def route(req: RouteRequest):
    """
    Kernfunktion:
    - Nimmt title+description
    - Vektorisierung via TF-IDF
    - Modell sagt Kategorie voraus + Konfidenz (Wahrscheinlichkeit)
    - Quality Gate:
        Wenn confidence < 0.60 -> human-in-the-loop (EAM Triage)
        sonst -> Zielteam aus label->team Mapping
    """
    # (1) Text wie im Training zusammensetzen
    text = f"{req.title} {req.description}".strip()

    # (2) TF-IDF Transform (nur transform, nicht fit!)
    X = vectorizer.transform([text])

    # (3) Wahrscheinlichkeit pro Klasse (Kategorie)
    probs = model.predict_proba(X)[0]

    # (4) Beste Klasse auswählen
    best_idx = int(probs.argmax())
    pred_label = model.classes_[best_idx]
    confidence = float(probs[best_idx])

    # (5) Quality Gate / Human-in-the-Loop
    # Wenn Konfidenz zu niedrig -> nicht automatisch routen
    needs_review = confidence < 0.60
    target_team = "EAM Triage" if needs_review else teams.get(pred_label, "EAM")

    # (6) Response für Demo/Swagger
    return {
        "category": pred_label,
        "target_team": target_team,
        "confidence": round(confidence, 3),
        "needs_human_review": needs_review
    }

# ============================================================
# Manuelles Retraining (PoC)
# ============================================================
@app.post("/train")
def retrain():
    """
    Falls tickets.csv angepasst wurde:
    -> Retraining per API auslösen (PoC).
    """
    train()
    return {"status": "retrained"}
