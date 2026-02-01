from fastapi import FastAPI
from fastapi.responses import Response
from pathlib import Path
from datetime import date
import csv
import re

# --- KI/NLP Add-on (klassische ML-Retrieval-Suche) ---
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

app = FastAPI(title="Repository Copilot", version="0.2.0")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
APPS_CSV = DATA_DIR / "applications.csv"

TECH_EOL_HINTS = {
    "java 8": "EOL (legacy Java 8)",
    "oracle 12": "EOL / legacy Oracle 12c",
    "php 7.4": "EOL (PHP 7.4)",
    "windows 2012": "EOL (Windows Server 2012)",
    "sharepoint 2013": "legacy SharePoint 2013",
    "drupal 7": "EOL (Drupal 7)",
    "jira server": "Server product often in sunset/migration phase",
    "python 3.8": "EOL (Python 3.8)",
}

# ---------- Daten / Utilities ----------

def read_apps() -> list[dict]:
    if not APPS_CSV.exists():
        return []
    with APPS_CSV.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def parse_date(s: str):
    s = (s or "").strip()
    if not s:
        return None
    try:
        return date.fromisoformat(s)
    except Exception:
        return None

def normalize(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())

def tech_hints(tech_stack: str) -> list[str]:
    t = normalize(tech_stack)
    hints = []
    for key, msg in TECH_EOL_HINTS.items():
        if key in t:
            hints.append(msg)
    return hints

def build_card(app_row: dict) -> dict:
    today = date.today()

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

    missing = []
    for k in ["owner_unit", "capability", "tech_stack", "eol_date", "interfaces_count", "data_class", "annual_cost", "criticality"]:
        if not (app_row.get(k) or "").strip():
            missing.append(k)

    risks = []

    if eol is None:
        risks.append("EOL date missing (cannot assess lifecycle risk)")
    else:
        days = (eol - today).days
        if days <= 0:
            risks.append(f"EOL passed on {eol.isoformat()} (urgent modernization/shutdown risk)")
        elif days <= 365:
            risks.append(f"EOL within 12 months ({eol.isoformat()})")

    try:
        iface_n = int(float((interfaces or "0").strip()))
    except Exception:
        iface_n = 0

    if (data_class or "").strip().upper() == "PII" and iface_n >= 10:
        risks.append("PII + many interfaces (higher compliance / integration risk)")

    for h in tech_hints(tech or ""):
        risks.append(f"Tech hint: {h}")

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

# ---------- KI/NLP: Semantic Search Index ----------

_ml_vectorizer: TfidfVectorizer | None = None
_ml_matrix = None
_ml_rows: list[dict] = []
_ml_feature_names: list[str] = []

def _row_to_document(r: dict) -> str:
    """
    Wir bauen aus strukturierten Feldern einen Text-"Dokumentstring".
    Das ist typisch für klassisches NLP-Retrieval (TF-IDF).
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
    global _ml_vectorizer, _ml_matrix, _ml_rows, _ml_feature_names

    rows = read_apps()
    _ml_rows = rows

    if not rows:
        _ml_vectorizer = None
        _ml_matrix = None
        _ml_feature_names = []
        return {"status": "empty", "indexed": 0}

    docs = [_row_to_document(r) for r in rows]

    # "KI-Aspekt": Text -> Vektorraum
    _ml_vectorizer = TfidfVectorizer(stop_words="english")
    _ml_matrix = _ml_vectorizer.fit_transform(docs)
    _ml_feature_names = list(_ml_vectorizer.get_feature_names_out())

    return {"status": "ok", "indexed": len(rows), "features": len(_ml_feature_names)}

def _top_terms_for_match(q_vec, doc_vec, k: int = 5) -> list[str]:
    """
    Mini-Erklärung: welche Begriffe tragen am meisten zur Ähnlichkeit bei?
    (nicht perfekt, aber super PoC-tauglich und "explainable")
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
    build_ml_index()

# ---------- Endpoints ----------

@app.get("/health")
def health():
    return {
        "status": "ok",
        "data_file_exists": APPS_CSV.exists(),
        "ml_index_ready": _ml_vectorizer is not None and _ml_matrix is not None,
        "ml_index_size": len(_ml_rows),
        "version": "0.2.0"
    }

@app.get("/apps")
def apps(limit: int = 20):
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
    rows = read_apps()
    for r in rows:
        if (r.get("app_id") or "").strip().upper() == app_id.strip().upper():
            return build_card(r)
    return Response(status_code=404, content=f"Unknown app_id: {app_id}")

@app.get("/search")
def search(q: str):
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

# --- NEU: KI/NLP Semantic Search ---
@app.get("/search_ml")
def search_ml(q: str, limit: int = 10):
    """
    KI-Aspekt: Semantische Suche per TF-IDF + Cosine Similarity (klassisches NLP/ML).
    Liefert Ranking + (kleine) erklärende Terms.
    """
    if _ml_vectorizer is None or _ml_matrix is None:
        # Versuch: Index bauen, falls z.B. CSV nachträglich gemountet wurde
        build_ml_index()

    if _ml_vectorizer is None or _ml_matrix is None or not _ml_rows:
        return {"query": q, "count": 0, "items": [], "note": "ML index not ready (no data?)"}

    q_clean = (q or "").strip()
    if not q_clean:
        return {"query": q, "count": 0, "items": [], "note": "Empty query"}

    q_vec = _ml_vectorizer.transform([q_clean])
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
    Wenn du data/applications.csv austauschst: einmal reindexen, fertig.
    """
    return build_ml_index()

@app.get("/qa")
def qa(q: str):
    """
    Tiny demo Q&A. Not an LLM – just deterministic rules that look useful in a PoC.
    """
    qn = normalize(q)
    rows = read_apps()
    today = date.today()

    m = re.search(r"(owner|owns|verantwort).*(a-\d+)", qn)
    if m:
        app_id = m.group(2).upper()
        for r in rows:
            if (r.get("app_id") or "").strip().upper() == app_id:
                return {"question": q, "answer": {"app_id": app_id, "owner_unit": r.get("owner_unit"), "name": r.get("name")}}
        return {"question": q, "answer": f"Unknown app_id: {app_id}"}

    if "eol" in qn and ("12" in qn or "year" in qn or "monat" in qn or "months" in qn or "passed" in qn):
        items = []
        for r in rows:
            eol = parse_date(r.get("eol_date"))
            if not eol:
                continue
            days = (eol - today).days
            if days <= 365:
                items.append({"app_id": r.get("app_id"), "name": r.get("name"), "eol_date": r.get("eol_date")})
        items.sort(key=lambda x: x["eol_date"])
        return {"question": q, "answer": {"count": len(items), "items": items[:25]}}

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
                items.append({"app_id": r.get("app_id"), "name": r.get("name"), "interfaces_count": iface_n})
        items.sort(key=lambda x: x["interfaces_count"], reverse=True)
        return {"question": q, "answer": {"count": len(items), "items": items[:25]}}

    s = search(q)
    return {"question": q, "answer": {"note": "Fallback to search()", **s}}
