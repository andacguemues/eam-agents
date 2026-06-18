from fastapi import FastAPI
from fastapi.responses import Response
from pathlib import Path
from datetime import date
import csv
import re

# ------------------------------------------------------------
# KI/NLP-Add-on: Klassisches ML-Retrieval (TF-IDF + Cosine Similarity)
# ------------------------------------------------------------
# Idee: Wir bauen aus jeder App einen „Dokument-Text“ und legen diesen
# in einem Vektorraum ab (TF-IDF). Anfragen werden ebenfalls vektorisiert
# und per Cosine Similarity gegen das Portfolio gerankt.
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# ------------------------------------------------------------
# Service-Metadaten
# ------------------------------------------------------------
app = FastAPI(title="Repository Copilot", version="0.2.0")

# ------------------------------------------------------------
# Dateistruktur / Pfade
# ------------------------------------------------------------
# BASE_DIR: Verzeichnis, in dem diese main.py liegt
# DATA_DIR: enthält Eingabedaten (CSV)
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
APPS_CSV = DATA_DIR / "applications.csv"

# ------------------------------------------------------------
# Heuristische Legacy-/EOL-Hinweise im Tech-Stack (PoC)
# ------------------------------------------------------------
# Diese Map ist bewusst einfach: String-Matching auf typische Legacy-Indikatoren.
TECH_EOL_HINTS = {
    "java 8": "EOL (Legacy Java 8)",
    "oracle 12": "EOL / Legacy Oracle 12c",
    "php 7.4": "EOL (PHP 7.4)",
    "windows 2012": "EOL (Windows Server 2012)",
    "sharepoint 2013": "Legacy SharePoint 2013",
    "drupal 7": "EOL (Drupal 7)",
    "jira server": "Jira Server (typisch in Sunset-/Migrationsphase)",
    "python 3.8": "EOL (Python 3.8)",
}

# ============================================================
# Daten / Utilities
# ============================================================

def read_apps() -> list[dict]:
    """
    Liest applications.csv ein und liefert eine Liste von Dicts zurück.
    Falls die Datei nicht existiert: leere Liste (PoC robust).
    """
    if not APPS_CSV.exists():
        return []
    with APPS_CSV.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def parse_date(s: str):
    """Parst ISO-Datum (YYYY-MM-DD). Gibt None zurück bei leer/ungültig."""
    s = (s or "").strip()
    if not s:
        return None
    try:
        return date.fromisoformat(s)
    except Exception:
        return None

def normalize(s: str) -> str:
    """
    Normalisiert Text für einfache Suche/Regeln:
    - trim
    - lowercase
    - Mehrfachspaces entfernen
    """
    return re.sub(r"\s+", " ", (s or "").strip().lower())

def tech_hints(tech_stack: str) -> list[str]:
    """
    Sucht in tech_stack nach bekannten Legacy-Indikatoren (TECH_EOL_HINTS).
    Ergebnis: Liste von Hinweisen, die in der App-Card als Risiko/Hinweis erscheinen.
    """
    t = normalize(tech_stack)
    hints = []
    for key, msg in TECH_EOL_HINTS.items():
        if key in t:
            hints.append(msg)
    return hints

def build_card(app_row: dict) -> dict:
    """
    Baut eine „Application Card“ (JSON) aus einer CSV-Zeile:
    - Stammdaten (Owner, Capability, Lifecycle, Tech, etc.)
    - missing_fields (Datenlücken)
    - risks (Risiko-/Hinweis-Flags für PoC)
    """
    today = date.today()

    # ----------------------------
    # Stammdaten aus CSV
    # ----------------------------
    app_id = app_row.get("app_id")
    name = app_row.get("name")
    owner = app_row.get("owner_unit")
    capability = app_row.get("capability")
    lifecycle = app_row.get("lifecycle_status")
    tech = app_row.get("tech_stack")
    eol = parse_date(app_row.get("eol_date"))
    interfaces = app_row.get("interfaces_count")
    data_class = app_row.get("data_class")
    annual_cost = app_row.get("annual_cost")
    criticality = app_row.get("criticality")

    # ----------------------------
    # Missing Fields Detection (Datenqualität / Completeness)
    # ----------------------------
    missing = []
    for k in [
        "owner_unit",
        "capability",
        "tech_stack",
        "eol_date",
        "interfaces_count",
        "data_class",
        "annual_cost",
        "criticality",
    ]:
        if not (app_row.get(k) or "").strip():
            missing.append(k)

    # ----------------------------
    # Risiko-Flags (PoC)
    # ----------------------------
    risks = []

    # (1) EOL-Flags (Lifecycle Risk)
    if eol is None:
        risks.append("EOL-Datum fehlt (Lifecycle-Risiko nicht bewertbar)")
    else:
        days = (eol - today).days
        if days <= 0:
            risks.append(f"EOL überschritten am {eol.isoformat()} (akuter Modernisierungs-/Abschaltbedarf)")
        elif days <= 365:
            risks.append(f"EOL innerhalb von 12 Monaten ({eol.isoformat()})")

    # (2) PII + viele Schnittstellen => erhöhtes Compliance-/Integrationsrisiko
    try:
        iface_n = int(float((interfaces or "0").strip()))
    except Exception:
        iface_n = 0

    if (data_class or "").strip().upper() == "PII" and iface_n >= 10:
        risks.append("PII + viele Schnittstellen (höheres Compliance-/Integrationsrisiko)")

    # (3) Tech-Hints (Legacy-Indikatoren)
    for h in tech_hints(tech or ""):
        risks.append(f"Tech-Hinweis: {h}")

    # ----------------------------
    # Ergebnis: Card
    # ----------------------------
    return {
        "app_id": app_id,
        "name": name,
        "owner_unit": owner,
        "capability": capability,
        "lifecycle_status": lifecycle,
        "tech_stack": tech,
        "eol_date": app_row.get("eol_date"),
        "interfaces_count": interfaces,
        "data_class": data_class,
        "annual_cost": annual_cost,
        "criticality": criticality,
        "missing_fields": missing,
        "risks": risks,
    }

# ============================================================
# KI/NLP: Semantic Search Index (TF-IDF)
# ============================================================

# Globale Variablen (PoC: Index im RAM)
_ml_vectorizer: TfidfVectorizer | None = None
_ml_matrix = None
_ml_rows: list[dict] = []
_ml_feature_names: list[str] = []

def _row_to_document(r: dict) -> str:
    """
    Wandelt eine App (strukturierte Felder) in einen Text-"Dokumentstring" um.
    Typisches Pattern für klassisches NLP-Retrieval (TF-IDF):
    -> strukturierte Daten werden suchbar, ohne LLM.
    """
    parts = [
        r.get("app_id", ""),
        r.get("name", ""),
        r.get("owner_unit", ""),
        r.get("capability", ""),
        r.get("lifecycle_status", ""),
        r.get("tech_stack", ""),
        r.get("data_class", ""),
        r.get("criticality", ""),
        r.get("eol_date", ""),
    ]
    return " ".join([p for p in parts if p])

def build_ml_index() -> dict:
    """
    Baut/aktualisiert den TF-IDF Index:
    - rows laden
    - Dokumentstrings bauen
    - TF-IDF vektorisieren
    Ergebnis: Matrix (_ml_matrix), damit /search_ml schnell ranken kann.
    """
    global _ml_vectorizer, _ml_matrix, _ml_rows, _ml_feature_names

    rows = read_apps()
    _ml_rows = rows

    if not rows:
        _ml_vectorizer = None
        _ml_matrix = None
        _ml_feature_names = []
        return {"status": "leer", "indexed": 0}

    docs = [_row_to_document(r) for r in rows]

    # KI-Aspekt: Text -> Vektorraum (TF-IDF)
    _ml_vectorizer = TfidfVectorizer(stop_words="english")
    _ml_matrix = _ml_vectorizer.fit_transform(docs)
    _ml_feature_names = list(_ml_vectorizer.get_feature_names_out())

    return {"status": "ok", "indexed": len(rows), "features": len(_ml_feature_names)}

def _top_terms_for_match(q_vec, doc_vec, k: int = 5) -> list[str]:
    """
    Mini-Explainability:
    Welche Begriffe tragen am stärksten zur Ähnlichkeit bei?

    Wir schneiden die gemeinsamen, gewichteten Terms aus query*doc heraus.
    Das ist nicht „perfekt“, aber sehr PoC-tauglich und nachvollziehbar.
    """
    if _ml_vectorizer is None or not _ml_feature_names:
        return []
    contrib = q_vec.multiply(doc_vec)
    if contrib.nnz == 0:
        return []
    idx = contrib.indices
    data = contrib.data
    top = idx[np.argsort(-data)][:k]
    return [str(_ml_feature_names[i]) for i in top]

@app.on_event("startup")
def on_startup():
    # PoC: Index beim Start einmal bauen, damit /search_ml sofort funktioniert
    build_ml_index()

# ============================================================
# Endpoints
# ============================================================

@app.get("/health")
def health():
    """Healthcheck + Index-Status (wichtig für Doku/Screenshots)."""
    return {
        "status": "ok",
        "data_file_exists": APPS_CSV.exists(),
        "ml_index_ready": _ml_vectorizer is not None and _ml_matrix is not None,
        "ml_index_size": len(_ml_rows),
        "version": "0.2.0"
    }

@app.get("/apps")
def apps(limit: int = 20):
    """
    Liefert eine kompakte App-Liste (für Portfolio-Übersicht im PoC).
    """
    rows = read_apps()
    items = []
    for r in rows[: max(1, min(limit, 100))]:
        items.append({
            "app_id": r.get("app_id"),
            "name": r.get("name"),
            "capability": r.get("capability"),
            "owner_unit": r.get("owner_unit"),
            "criticality": r.get("criticality"),
        })
    return {"count": len(rows), "items": items}

@app.get("/app/{app_id}")
def app_by_id(app_id: str):
    """
    Liefert die vollständige Application Card für eine App-ID.
    (Hier siehst du missing_fields + risks sehr gut im Screenshot.)
    """
    rows = read_apps()
    for r in rows:
        if (r.get("app_id") or "").strip().upper() == app_id.strip().upper():
            return build_card(r)
    return Response(status_code=404, content=f"Unbekannte app_id: {app_id}")

@app.get("/search")
def search(q: str):
    """
    Einfache Textsuche (string contains) über ausgewählte Felder.
    -> bewusst deterministisch (PoC).
    """
    qn = normalize(q)
    rows = read_apps()
    hits = []
    for r in rows:
        blob = " | ".join([
            r.get("app_id",""),
            r.get("name",""),
            r.get("owner_unit",""),
            r.get("capability",""),
            r.get("tech_stack",""),
            r.get("lifecycle_status",""),
        ])
        if qn in normalize(blob):
            hits.append({
                "app_id": r.get("app_id"),
                "name": r.get("name"),
                "capability": r.get("capability"),
                "owner_unit": r.get("owner_unit")
            })
    return {"query": q, "count": len(hits), "items": hits[:50]}

# ------------------------------------------------------------
# NEU: KI/NLP Semantic Search
# ------------------------------------------------------------
@app.get("/search_ml")
def search_ml(q: str, limit: int = 10):
    """
    KI-Aspekt: Semantische Suche per TF-IDF + Cosine Similarity (klassisches NLP/ML).

    Output:
    - Ranking der ähnlichsten Apps
    - score: Ähnlichkeit
    - why_terms: 3–5 Begriffe als Mini-Erklärung, warum das Ergebnis passt
    """
    if _ml_vectorizer is None or _ml_matrix is None:
        # Falls CSV nachträglich gemountet/aktualisiert wurde: Index versuchen zu bauen
        build_ml_index()

    if _ml_vectorizer is None or _ml_matrix is None or not _ml_rows:
        return {"query": q, "count": 0, "items": [], "note": "ML-Index nicht bereit (keine Daten?)"}

    q_clean = (q or "").strip()
    if not q_clean:
        return {"query": q, "count": 0, "items": [], "note": "Leere Query"}

    # Query in Vektorraum transformieren
    q_vec = _ml_vectorizer.transform([q_clean])

    # Ähnlichkeit gegen alle Dokumente im Portfolio
    sims = cosine_similarity(q_vec, _ml_matrix).flatten()

    # Top-N holen
    n = max(1, min(int(limit), 50))
    order = np.argsort(-sims)[:n]

    items = []
    for idx in order:
        score = float(sims[idx])
        r = _ml_rows[int(idx)]
        if score <= 0.0:
            continue

        doc_vec = _ml_matrix[int(idx)]
        why_terms = _top_terms_for_match(q_vec, doc_vec, k=5)

        items.append({
            "app_id": r.get("app_id"),
            "name": r.get("name"),
            "capability": r.get("capability"),
            "owner_unit": r.get("owner_unit"),
            "score": round(score, 3),
            "why_terms": why_terms
        })

    return {"query": q, "count": len(items), "items": items}

@app.post("/reindex")
def reindex():
    """
    Wenn du data/applications.csv austauschst:
    -> einmal reindexen, fertig.
    """
    return build_ml_index()

@app.get("/qa")
def qa(q: str):
    """
    Mini-Demo Q&A (kein LLM):
    Deterministische Regeln, die in einer PoC-Demo „LLM-ähnlich“ wirken,
    aber vollständig nachvollziehbar bleiben.
    """
    qn = normalize(q)
    rows = read_apps()
    today = date.today()

    # (1) Owner-Fragen: "Who owns A-007?" / "Wer ist verantwortlich für A-007?"
    m = re.search(r"(owner|owns|verantwort).*(a-\d+)", qn)
    if m:
        app_id = m.group(2).upper()
        for r in rows:
            if (r.get("app_id") or "").strip().upper() == app_id:
                return {
                    "question": q,
                    "answer": {"app_id": app_id, "owner_unit": r.get("owner_unit"), "name": r.get("name")}
                }
        return {"question": q, "answer": f"Unbekannte app_id: {app_id}"}

    # (2) EOL-Listen: Apps, die EOL <= 12 Monate oder EOL überschritten haben
    if "eol" in qn and ("12" in qn or "year" in qn or "monat" in qn or "months" in qn or "passed" in qn):
        items = []
        for r in rows:
            eol = parse_date(r.get("eol_date"))
            if not eol:
                continue
            days = (eol - today).days
            if days <= 365:
                items.append({
                    "app_id": r.get("app_id"),
                    "name": r.get("name"),
                    "eol_date": r.get("eol_date")
                })
        items.sort(key=lambda x: x["eol_date"])
        return {"question": q, "answer": {"count": len(items), "items": items[:25]}}

    # (3) PII + viele Interfaces
    if ("pii" in qn or "personen" in qn) and ("interface" in qn or "schnitt" in qn):
        items = []
        for r in rows:
            if (r.get("data_class") or "").strip().upper() != "PII":
                continue
            try:
                iface_n = int(float((r.get("interfaces_count") or "0").strip()))
            except Exception:
                iface_n = 0
            if iface_n >= 10:
                items.append({
                    "app_id": r.get("app_id"),
                    "name": r.get("name"),
                    "interfaces_count": iface_n
                })
        items.sort(key=lambda x: x["interfaces_count"], reverse=True)
        return {"question": q, "answer": {"count": len(items), "items": items[:25]}}

    # Fallback: einfache Textsuche
    s = search(q)
    return {"question": q, "answer": {"note": "Fallback auf /search", **s}}
