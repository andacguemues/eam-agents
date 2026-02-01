from fastapi import FastAPI
from fastapi.responses import Response
from pathlib import Path
from datetime import date
import csv
import math

# --- KI/ML Add-on: Anomaly Detection (klassische ML) ---
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

app = FastAPI(title="Decommissioning Scout", version="0.2.0")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "out"

APPS_CSV = DATA_DIR / "applications.csv"
USAGE_CSV = DATA_DIR / "usage.csv"

WEIGHTS = {
    "eol_risk": 0.35,
    "cost": 0.20,
    "low_usage": 0.25,
    "redundancy": 0.20,
}

CRIT_PENALTY = {
    "High": 0.40,
    "Medium": 0.20,
    "Low": 0.05,
}

# ------------------ Helpers ------------------

def parse_date(s: str) -> date | None:
    s = (s or "").strip()
    if not s:
        return None
    try:
        return date.fromisoformat(s)
    except Exception:
        return None

def to_int(s: str, default: int = 0) -> int:
    try:
        return int(float((s or "").strip()))
    except Exception:
        return default

def to_float(s: str, default: float = 0.0) -> float:
    try:
        return float((s or "").strip())
    except Exception:
        return default

def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))

def norm(x: float, mn: float, mx: float) -> float:
    if mx <= mn:
        return 0.0
    return (x - mn) / (mx - mn)

def read_csv_dict(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def load_data() -> tuple[list[dict], dict[str, dict]]:
    apps = read_csv_dict(APPS_CSV)
    usage_map: dict[str, dict] = {}
    if USAGE_CSV.exists():
        for row in read_csv_dict(USAGE_CSV):
            usage_map[row["app_id"]] = row
    return apps, usage_map

# ------------------ ML / KI: Anomaly Detection ------------------

_ml_scaler: StandardScaler | None = None
_ml_model: IsolationForest | None = None
_ml_ready: bool = False

def _crit_to_num(crit: str) -> float:
    c = (crit or "Medium").strip().lower()
    if c == "high":
        return 2.0
    if c == "low":
        return 0.0
    return 1.0  # medium default

def _build_feature_rows(apps: list[dict], usage_map: dict[str, dict]) -> tuple[list[str], np.ndarray, dict]:
    """
    Features pro App (numerisch):
    - eol_days (negativ => schon EOL)
    - annual_cost
    - activity (log users + 0.5 log txns)
    - interfaces_count
    - redundancy (0/1)
    - criticality_num (0..2)
    - pii_flag (0/1)

    Klassisches ML: daraus lernen wir ein Modell, das "ungewöhnliche" Apps flagged.
    """
    today = date.today()

    # redundancy counts
    cap_count: dict[str, int] = {}
    for a in apps:
        cap = (a.get("capability") or "Unknown").strip()
        cap_count[cap] = cap_count.get(cap, 0) + 1

    ids: list[str] = []
    feats: list[list[float]] = []

    # for heuristic explanations later
    raw_cache = {
        "costs": [],
        "activities": [],
        "eol_days": [],
        "iface": []
    }

    for a in apps:
        app_id = a.get("app_id") or ""
        ids.append(app_id)

        # eol days
        eol = parse_date(a.get("eol_date"))
        if eol is None:
            eol_days = 9999.0  # unknown => "far away" to avoid false anomalies
        else:
            eol_days = float((eol - today).days)

        cost = float(to_float(a.get("annual_cost"), 0.0))

        # activity
        u = usage_map.get(app_id, {})
        users = to_int(u.get("monthly_users"), 0)
        txns = to_int(u.get("monthly_transactions"), 0)
        activity = float(math.log1p(users) + 0.5 * math.log1p(txns))

        # interfaces
        iface = float(to_int(a.get("interfaces_count"), 0))

        # redundancy
        cap = (a.get("capability") or "Unknown").strip()
        redundancy = 1.0 if cap_count.get(cap, 0) > 1 else 0.0

        crit_num = _crit_to_num(a.get("criticality") or "Medium")
        pii_flag = 1.0 if (a.get("data_class") or "").strip().upper() == "PII" else 0.0

        feats.append([eol_days, cost, activity, iface, redundancy, crit_num, pii_flag])

        raw_cache["costs"].append(cost)
        raw_cache["activities"].append(activity)
        raw_cache["eol_days"].append(eol_days)
        raw_cache["iface"].append(iface)

    return ids, np.array(feats, dtype=float), raw_cache

def train_ml():
    """
    Trainiert ein IsolationForest-Modell auf den Portfolio-Features.
    Deterministisch (random_state), PoC-tauglich.
    """
    global _ml_scaler, _ml_model, _ml_ready

    apps, usage_map = load_data()
    if not apps:
        _ml_scaler = None
        _ml_model = None
        _ml_ready = False
        return {"status": "empty", "trained": False, "n": 0}

    ids, X, _ = _build_feature_rows(apps, usage_map)

    _ml_scaler = StandardScaler()
    Xs = _ml_scaler.fit_transform(X)

    # contamination: Anteil erwarteter Ausreißer (PoC: wir wollen sichtbar was finden)
    _ml_model = IsolationForest(
        n_estimators=200,
        contamination=0.20,
        random_state=42
    )
    _ml_model.fit(Xs)

    _ml_ready = True
    return {"status": "ok", "trained": True, "n": len(ids), "features": X.shape[1]}

def ml_anomaly_map() -> dict[str, dict]:
    """
    Berechnet pro App: anomaly_score + Flag + kleine heuristische Erklärung.
    """
    if not _ml_ready or _ml_scaler is None or _ml_model is None:
        train_ml()

    if not _ml_ready or _ml_scaler is None or _ml_model is None:
        return {}

    apps, usage_map = load_data()
    ids, X, raw = _build_feature_rows(apps, usage_map)
    Xs = _ml_scaler.transform(X)

    # decision_function: höher = "normaler", niedriger = "anomaler"
    decision = _ml_model.decision_function(Xs)
    pred = _ml_model.predict(Xs)  # -1 anomaly, 1 normal

    # Heuristik-Schwellen (für explainability)
    costs = np.array(raw["costs"], dtype=float)
    acts = np.array(raw["activities"], dtype=float)
    eol_days = np.array(raw["eol_days"], dtype=float)

    cost_hi = float(np.quantile(costs, 0.80)) if len(costs) else 0.0
    act_lo = float(np.quantile(acts, 0.20)) if len(acts) else 0.0

    out: dict[str, dict] = {}
    for i, app_id in enumerate(ids):
        # anomaly_score: wir drehen Vorzeichen um (höher = auffälliger)
        anomaly_score = float(-decision[i])
        is_anomaly = bool(pred[i] == -1)

        reasons = []
        if costs[i] >= cost_hi and costs[i] > 0:
            reasons.append("Cost outlier (top 20%)")
        if acts[i] <= act_lo:
            reasons.append("Usage/activity outlier (bottom 20%)")
        if eol_days[i] < 0:
            reasons.append("EOL already passed")
        elif 0 <= eol_days[i] <= 365:
            reasons.append("EOL within 12 months")

        out[app_id] = {
            "ml_is_anomaly": is_anomaly,
            "ml_anomaly_score": round(anomaly_score, 3),
            "ml_reasons": reasons[:3]
        }
    return out

@app.on_event("startup")
def on_startup():
    # ML train on container startup (PoC convenience)
    train_ml()

# ------------------ Core logic (unchanged PoC scoring) ------------------

def compute_scores() -> list[dict]:
    apps, usage_map = load_data()
    today = date.today()

    cap_count: dict[str, int] = {}
    for a in apps:
        cap = (a.get("capability") or "Unknown").strip()
        cap_count[cap] = cap_count.get(cap, 0) + 1

    costs = [to_float(a.get("annual_cost")) for a in apps] if apps else [0.0]
    cost_min, cost_max = min(costs), max(costs)

    activities = []
    for a in apps:
        u = usage_map.get(a["app_id"], {})
        users = to_int(u.get("monthly_users"))
        txns = to_int(u.get("monthly_transactions"))
        activity = math.log1p(users) + 0.5 * math.log1p(txns)
        activities.append(activity)
    act_min, act_max = (min(activities), max(activities)) if activities else (0.0, 1.0)

    results = []
    for a, activity in zip(apps, activities):
        app_id = a["app_id"]
        crit = (a.get("criticality") or "Medium").strip()
        data_class = (a.get("data_class") or "None").strip()

        eol = parse_date(a.get("eol_date"))
        if eol is None:
            eol_risk = 0.50
        else:
            days = (eol - today).days
            if days <= 0:
                eol_risk = 1.00
            elif days <= 365:
                eol_risk = (365 - days) / 365
            else:
                eol_risk = 0.00

        cost = to_float(a.get("annual_cost"))
        cost_score = clamp(norm(cost, cost_min, cost_max))

        usage_norm = clamp(norm(activity, act_min, act_max))
        low_usage = 1.0 - usage_norm

        u = usage_map.get(app_id, {})
        last_active = parse_date(u.get("last_active_date", ""))
        if last_active:
            inactive_days = (today - last_active).days
            if inactive_days >= 180:
                low_usage = clamp(low_usage + 0.20)
            elif inactive_days >= 90:
                low_usage = clamp(low_usage + 0.10)

        cap = (a.get("capability") or "Unknown").strip()
        redundancy = 1.0 if cap_count.get(cap, 0) > 1 else 0.0

        contrib = {
            "eol_risk": WEIGHTS["eol_risk"] * eol_risk,
            "cost": WEIGHTS["cost"] * cost_score,
            "low_usage": WEIGHTS["low_usage"] * low_usage,
            "redundancy": WEIGHTS["redundancy"] * redundancy,
        }
        base = sum(contrib.values())

        penalty = CRIT_PENALTY.get(crit, 0.20)
        if data_class.upper() == "PII":
            penalty = clamp(penalty + 0.10, 0.0, 0.60)

        score = round(100 * base * (1.0 - penalty))

        reason_text = {
            "eol_risk": "EOL risk (End-of-Life) is high/near",
            "cost": "Annual cost is high (shutdown lever)",
            "low_usage": "Usage is low / inactivity detected",
            "redundancy": "Redundant capability (similar apps exist)",
        }
        top_keys = sorted(contrib.keys(), key=lambda k: contrib[k], reverse=True)[:3]
        top_3_reasons = [reason_text[k] for k in top_keys]

        if score >= 70:
            recommended = "Plan"
        elif score >= 50:
            recommended = "Assess"
        else:
            recommended = "Do Not Touch"

        if crit == "High" and recommended == "Plan":
            recommended = "Assess"

        results.append({
            "app_id": app_id,
            "name": a.get("name"),
            "capability": cap,
            "criticality": crit,
            "data_class": data_class,
            "decom_score": score,
            "top_3_reasons": top_3_reasons,
            "recommended_action": recommended,
        })

    results.sort(key=lambda x: x["decom_score"], reverse=True)
    return results

def build_top10_md(items: list[dict]) -> str:
    lines = []
    lines.append("# Top 10 Decommission Candidates")
    lines.append("")
    for i, it in enumerate(items[:10], start=1):
        lines.append(f"## {i}. {it['name']} ({it['app_id']}) — Score {it['decom_score']}")
        lines.append(f"- Capability: {it['capability']}")
        lines.append(f"- Criticality: {it['criticality']} | Data: {it['data_class']}")
        lines.append(f"- Recommended: **{it['recommended_action']}**")
        lines.append("- Reasons:")
        for r in it["top_3_reasons"]:
            lines.append(f"  - {r}")
        lines.append("")
    return "\n".join(lines)

# ------------------ API ------------------

@app.get("/health")
def health():
    return {
        "status": "ok",
        "ml_ready": _ml_ready,
        "ml_model": "IsolationForest" if _ml_ready else None,
        "version": "0.2.0"
    }

@app.get("/candidates")
def candidates(limit: int = 10, include_ml: bool = False):
    """
    include_ml=true => ergänzt pro App die ML-Anomaly-Infos (PoC-friendly, optional).
    """
    items = compute_scores()
    items = items[: max(1, min(limit, 50))]

    if include_ml:
        amap = ml_anomaly_map()
        for it in items:
            extra = amap.get(it["app_id"])
            if extra:
                it.update(extra)

    return {"count": len(compute_scores()), "items": items}

@app.get("/top10.md")
def top10_md():
    items = compute_scores()
    md = build_top10_md(items)
    return Response(content=md, media_type="text/markdown; charset=utf-8")

@app.post("/run")
def run():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    items = compute_scores()

    scores_path = OUT_DIR / "scores.csv"
    with scores_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "app_id", "name", "capability", "criticality", "data_class",
            "decom_score", "recommended_action", "top_3_reasons"
        ])
        w.writeheader()
        for it in items:
            row = dict(it)
            row["top_3_reasons"] = " | ".join(it["top_3_reasons"])
            w.writerow(row)

    md_path = OUT_DIR / "top10.md"
    md_path.write_text(build_top10_md(items), encoding="utf-8")

    return {
        "status": "ok",
        "generated": {
            "scores_csv": str(scores_path),
            "top10_md": str(md_path)
        },
        "top1_preview": items[0] if items else None
    }

# --- NEU: KI-Endpunkte ---
@app.get("/anomalies")
def anomalies(limit: int = 10):
    """
    KI-Aspekt: zeigt die auffälligsten (anomalen) Apps – unabhängig vom Heuristik-Score.
    """
    items = compute_scores()
    amap = ml_anomaly_map()

    enriched = []
    for it in items:
        extra = amap.get(it["app_id"])
        if not extra:
            continue
        row = dict(it)
        row.update(extra)
        enriched.append(row)

    # sort: higher anomaly_score first
    enriched.sort(key=lambda x: x.get("ml_anomaly_score", 0.0), reverse=True)
    return {"count": len(enriched), "items": enriched[: max(1, min(limit, 50))]}

@app.post("/train_ml")
def train_ml_endpoint():
    """
    Falls Daten geändert wurden: ML neu trainieren.
    """
    return train_ml()
