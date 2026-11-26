"""FinRisk API: scores a company's bankruptcy risk and explains the score.

Run from the project root:
    .venv/Scripts/python -m uvicorn backend.main:app --reload
then open http://127.0.0.1:8000

Everything the model needs comes from files written by the notebooks:
    models/final_model.joblib   calibrated model -> the probability shown to users
    models/base_model.joblib    uncalibrated pipeline -> SHAP explanations
    models/model_card.json      features, threshold, risk bands, test metrics
    data/demo/us_demo.csv       30 companies the model never saw
"""
from __future__ import annotations

import json
import math
import sys
import warnings
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.features import FEATURE_INFO, PRETTY_NAMES, RAW_FIELDS, build_features

warnings.filterwarnings("ignore")  # sklearn feature-name and version notices are noise here

MODELS, DEMO_CSV, FRONTEND = ROOT / "models", ROOT / "data" / "demo" / "us_demo.csv", ROOT / "frontend"

CARD = json.loads((MODELS / "model_card.json").read_text())
FEATURES: list[str] = CARD["features"]
THRESHOLD: float = CARD["threshold"]
BANDS: dict[str, list[float]] = CARD["risk_bands"]
FINAL_MODEL = joblib.load(MODELS / "final_model.joblib")
BASE_MODEL = joblib.load(MODELS / "base_model.joblib")
CLIP = BASE_MODEL.named_steps["clip"]
SCALER = BASE_MODEL.named_steps.get("scale")  # only for logistic regression
EXPLAINER = (shap.LinearExplainer(BASE_MODEL.named_steps["model"], np.zeros((1, len(FEATURES))))
             if SCALER is not None else shap.TreeExplainer(BASE_MODEL.named_steps["model"]))
BASE_RATE = CARD["data"]["test_positive_rate"]

# The app lists 8 of the 30 demo companies, picked to show every kind of outcome honestly:
# failures caught, failures missed, a false alarm, and healthy companies correctly scored low.
# The other 22 are still unseen by the model; some are exported as upload CSVs (data/demo/upload/).
DEMO_SHOWCASE = [
    "C_7770", "C_4572",   # failed, flagged high: caught
    "C_1747",             # survived but flagged: false alarm
    "C_1665",             # failed, medium: missed by the flag
    "C_6268",             # failed, low: clearly missed
    "C_5020",             # survived, medium (just under the threshold)
    "C_1514", "C_848",    # survived, low
]
DEMO_RAW = pd.read_csv(DEMO_CSV)
DEMO_RAW = DEMO_RAW[DEMO_RAW.company_name.isin(DEMO_SHOWCASE)].reset_index(drop=True)

STATEMENTS = {
    "Balance sheet": ["total_assets", "current_assets", "inventory", "total_receivables", "total_liabilities",
                      "total_current_liabilities", "total_long_term_debt", "retained_earnings"],
    "Income statement": ["total_revenue", "net_sales", "cost_of_goods_sold", "gross_profit",
                         "total_operating_expenses", "ebitda", "depreciation_amortization", "ebit", "net_income"],
    "Market": ["market_value"],
}
assert sorted(sum(STATEMENTS.values(), [])) == sorted(RAW_FIELDS)


class Statements(BaseModel):
    """One year of raw values, in $ millions (same units as the training data)."""
    current_assets: float
    cost_of_goods_sold: float
    depreciation_amortization: float
    ebitda: float
    inventory: float
    net_income: float
    total_receivables: float
    market_value: float
    net_sales: float
    total_assets: float = Field(gt=0, description="must be positive: almost every ratio divides by it")
    total_long_term_debt: float
    ebit: float
    gross_profit: float
    total_current_liabilities: float
    retained_earnings: float
    total_revenue: float
    total_liabilities: float
    total_operating_expenses: float

    @model_validator(mode="after")
    def finite(self):
        bad = [k for k, v in self.model_dump().items() if not math.isfinite(v)]
        if bad:
            raise ValueError(f"not a finite number: {', '.join(bad)}")
        return self


class ScoreRequest(BaseModel):
    current: Statements
    previous: Statements | None = None  # optional; enables the trend features


def band_of(p: float) -> str:
    if p >= BANDS["high"][0]:
        return "high"
    return "medium" if p >= BANDS["medium"][0] else "low"


def altman_zone(z: float) -> str:
    return "distress" if z < 1.81 else ("grey" if z < 2.99 else "safe")


def score_rows(raw: pd.DataFrame) -> dict:
    """raw: 1 row (this year) or 2 rows (previous, this year) of the 18 raw values."""
    raw = raw.reset_index(drop=True)
    if len(raw) == 2:  # build_features computes trends within a company, ordered by year
        raw = raw.assign(company_name="input", year=[0, 1])
    feats = build_features(raw)
    x = feats.iloc[[-1]][FEATURES]

    prob = float(FINAL_MODEL.predict_proba(x)[0, 1])
    raw_score = float(BASE_MODEL.predict_proba(x)[0, 1])

    xs = CLIP.transform(x)
    if SCALER is not None:
        xs = pd.DataFrame(SCALER.transform(xs), columns=FEATURES)
    sv = EXPLAINER(xs)
    values, base = sv.values[0], np.atleast_1d(sv.base_values[0])
    if values.ndim == 2:  # tree models return one column per class; keep "fails"
        values, base = values[:, 1], base[1]
    else:
        base = base[0]

    contributions = sorted(
        ({"feature": f, "label": FEATURE_INFO[f][0], "format": FEATURE_INFO[f][1],
          "value": float(x.iloc[0][f]), "shap": float(s)} for f, s in zip(FEATURES, values)),
        key=lambda c: abs(c["shap"]), reverse=True)

    z = float(feats.iloc[-1]["altman_z"])
    return {
        "probability": prob,
        "band": band_of(prob),
        "flagged": prob >= THRESHOLD,
        "relative_risk": prob / BASE_RATE,
        "altman_z": z,
        "altman_zone": altman_zone(z),
        "has_history": len(raw) == 2,
        "explanation": {
            "scale": "probability" if SCALER is None else "log-odds",
            "base_value": float(base),
            "raw_score": raw_score,
            "contributions": contributions,
        },
    }


app = FastAPI(title="FinRisk", description="Bankruptcy risk within about two years, with SHAP explanations.")


@app.get("/api/meta")
def meta():
    return {
        "model": CARD["model"],
        "target": CARD["target"],
        "threshold": THRESHOLD,
        "bands": BANDS,
        "base_rate": BASE_RATE,
        "test": CARD["test"],
        "test_baselines": CARD["test_baselines"],
        "trained_at": CARD["trained_at"],
        "statements": {name: [{"field": f, "label": PRETTY_NAMES[f]} for f in fields]
                       for name, fields in STATEMENTS.items()},
    }


@lru_cache(maxsize=1)
def demo_list() -> list[dict]:
    feats = build_features(DEMO_RAW)
    latest = DEMO_RAW["is_latest"] == 1
    probs = FINAL_MODEL.predict_proba(feats.loc[latest, FEATURES])[:, 1]
    rows = DEMO_RAW.loc[latest, ["company_name", "year", "true_label"]].assign(probability=probs)
    rows["band"] = rows.probability.map(band_of)
    return rows.sort_values("probability", ascending=False).to_dict(orient="records")


@app.get("/api/demo")
def demo():
    return demo_list()


@app.get("/api/demo/{company}")
def demo_company(company: str):
    rows = DEMO_RAW[DEMO_RAW.company_name == company].sort_values("year")
    if rows.empty:
        raise HTTPException(404, f"unknown demo company {company!r}")
    rows = rows[rows.year <= rows.loc[rows.is_latest == 1, "year"].iloc[0]].tail(2)
    result = score_rows(rows[RAW_FIELDS])
    latest = rows.iloc[-1]
    result["company"] = {"name": company, "year": int(latest.year), "true_label": latest.true_label}
    result["inputs"] = {
        "current": rows.iloc[-1][RAW_FIELDS].astype(float).to_dict(),
        "previous": rows.iloc[0][RAW_FIELDS].astype(float).to_dict() if len(rows) == 2 else None,
    }
    return result


@app.post("/api/score")
def score(req: ScoreRequest):
    years = [req.previous, req.current] if req.previous else [req.current]
    return score_rows(pd.DataFrame([y.model_dump() for y in years])[RAW_FIELDS])


app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")
