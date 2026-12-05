from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    "company_size",
    "website_visits",
    "email_opens",
    "response_hours",
    "industry_fit",
    "scope_complexity",
]


def generate_leads_dataset(n_samples: int = 800, seed: int = 42) -> pd.DataFrame:
    """Generate deterministic 800-row B2B lead dataset matching project ranges."""
    rng = np.random.default_rng(seed)

    company_size = rng.integers(5, 301, size=n_samples)
    website_visits = rng.integers(0, 21, size=n_samples)
    email_opens = rng.integers(0, 11, size=n_samples)
    response_hours = np.round(rng.uniform(0.5, 96.0, size=n_samples), 1)
    industry_fit = rng.integers(1, 6, size=n_samples)
    scope_complexity = rng.integers(1, 5, size=n_samples)

    df = pd.DataFrame(
        {
            "company_size": company_size,
            "website_visits": website_visits,
            "email_opens": email_opens,
            "response_hours": response_hours,
            "industry_fit": industry_fit,
            "scope_complexity": scope_complexity,
        }
    )

    z = (df[FEATURE_COLS] - df[FEATURE_COLS].mean()) / df[FEATURE_COLS].std(ddof=0)
    logits = 1.75 * (
        1.21 * z["website_visits"]
        + 0.98 * z["email_opens"]
        + 0.94 * z["company_size"]
        + 0.82 * z["industry_fit"]
        - 0.89 * z["response_hours"]
        + 0.25 * z["scope_complexity"]
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    df["converted"] = rng.binomial(1, probs)

    deal_signal = (
        4500.0
        + 145.0 * company_size
        + 6800.0 * scope_complexity
        + 2600.0 * industry_fit
        + 420.0 * website_visits
        - 25.0 * response_hours
    )
    deal_noise = rng.normal(0.0, 4100.0, size=n_samples)
    df["deal_value"] = np.round(np.clip(deal_signal + deal_noise, 2500.0, None), 2)
    return df


def build_pipeline() -> dict:
    """Split 80/20 stratified, fit StandardScaler, and train all ML models."""
    df = generate_leads_dataset(n_samples=800, seed=42)
    X = df[FEATURE_COLS]
    y_conv = df["converted"]
    y_deal = df["deal_value"]

    X_train, X_test, y_conv_train, y_conv_test, y_deal_train, y_deal_test = train_test_split(
        X, y_conv, y_deal, test_size=0.2, stratify=y_conv, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Classification models
    log_model = LogisticRegression(random_state=42, max_iter=1000).fit(X_train_scaled, y_conv_train)
    knn_model = KNeighborsClassifier(n_neighbors=7).fit(X_train_scaled, y_conv_train)
    rf_clf = RandomForestClassifier(n_estimators=200, random_state=42).fit(X_train_scaled, y_conv_train)
    gb_clf = GradientBoostingClassifier(random_state=42).fit(X_train_scaled, y_conv_train)

    # Regression models
    lin_model = LinearRegression().fit(X_train_scaled, y_deal_train)
    rf_reg = RandomForestRegressor(n_estimators=200, random_state=42).fit(X_train_scaled, y_deal_train)
    gb_reg = GradientBoostingRegressor(random_state=42).fit(X_train_scaled, y_deal_train)

    clf_benchmarks = []
    for name, model, desc in [
        ("Logistic Regression", log_model, "Calibrated linear decision boundary"),
        ("KNN (k=7)", knn_model, "Non-parametric neighbor matching"),
        ("Random Forest Classifier", rf_clf, "Ensemble of 200 decision trees"),
        ("Gradient Boosting Classifier", gb_clf, "Sequential boosted classification trees"),
    ]:
        preds = model.predict(X_test_scaled)
        probs = model.predict_proba(X_test_scaled)[:, 1]
        clf_benchmarks.append(
            {
                "model": name,
                "description": desc,
                "accuracy": round(float(accuracy_score(y_conv_test, preds)) * 100.0, 1),
                "roc_auc": round(float(roc_auc_score(y_conv_test, probs)), 3),
            }
        )

    reg_benchmarks = []
    for name, model, desc in [
        ("Linear Regression", lin_model, "Strong deal-value variance fit"),
        ("Random Forest Regressor", rf_reg, "Non-linear ensemble revenue fit"),
        ("Gradient Boosting Regressor", gb_reg, "Sequential residual-refined forecast"),
    ]:
        preds = model.predict(X_test_scaled)
        reg_benchmarks.append(
            {
                "model": name,
                "description": desc,
                "r2": round(float(r2_score(y_deal_test, preds)), 3),
                "mae": round(float(mean_absolute_error(y_deal_test, preds)), 0),
            }
        )

    weights = [
        {"feature": feat, "weight": round(float(w), 3)}
        for feat, w in zip(FEATURE_COLS, log_model.coef_[0])
    ]
    weights.sort(key=lambda x: x["weight"], reverse=True)

    return {
        "df": df,
        "scaler": scaler,
        "log_model": log_model,
        "knn_model": knn_model,
        "rf_clf": rf_clf,
        "gb_clf": gb_clf,
        "lin_model": lin_model,
        "rf_reg": rf_reg,
        "gb_reg": gb_reg,
        "X_train": X_train.reset_index(drop=True),
        "y_conv_train": y_conv_train.reset_index(drop=True),
        "y_deal_train": y_deal_train.reset_index(drop=True),
        "weights": weights,
        "clf_benchmarks": clf_benchmarks,
        "reg_benchmarks": reg_benchmarks,
    }


def route_outreach_tier(score_pct: float) -> tuple[str, str]:
    if score_pct >= 70.0:
        return "Tier 1: High Priority", "Immediate phone call and custom proposal."
    if score_pct >= 40.0:
        return "Tier 2: Medium Priority", "Personalized multi-touch email follow-up sequence."
    return "Tier 3: Low Priority", "Low-touch automated newsletter nurture track."


STATE = build_pipeline()

app = FastAPI(
    title="Smart Lead & Outreach Priority Scorer API",
    version="1.0.0",
)

# Allow Lovable preview & production origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class LeadInput(BaseModel):
    company_size: int = Field(120, ge=5, le=300)
    website_visits: int = Field(11, ge=0, le=20)
    email_opens: int = Field(6, ge=0, le=10)
    response_hours: float = Field(12.0, ge=0.5, le=96.0)
    industry_fit: int = Field(4, ge=1, le=5)
    scope_complexity: int = Field(3, ge=1, le=4)
    logistic_weight: float = Field(0.5, ge=0.0, le=1.0)


@app.get("/")
def health_check():
    return {"status": "ok", "service": "Smart Lead & Outreach Priority Scorer API"}


@app.post("/predict")
def predict_lead(lead: LeadInput):
    lead_df = pd.DataFrame([{col: getattr(lead, col) for col in FEATURE_COLS}])
    lead_scaled = STATE["scaler"].transform(lead_df)

    log_prob = float(STATE["log_model"].predict_proba(lead_scaled)[0, 1]) * 100.0
    knn_prob = float(STATE["knn_model"].predict_proba(lead_scaled)[0, 1]) * 100.0
    blended = lead.logistic_weight * log_prob + (1.0 - lead.logistic_weight) * knn_prob
    deal_val = max(0.0, float(STATE["lin_model"].predict(lead_scaled)[0]))
    tier, playbook = route_outreach_tier(blended)

    distances, indices = STATE["knn_model"].kneighbors(lead_scaled, n_neighbors=7)
    nearest_leads = []
    for dist, idx in zip(distances[0], indices[0]):
        row = STATE["X_train"].iloc[idx].to_dict()
        row["converted"] = int(STATE["y_conv_train"].iloc[idx])
        row["deal_value"] = round(float(STATE["y_deal_train"].iloc[idx]), 2)
        row["distance"] = round(float(dist), 3)
        nearest_leads.append(row)

    return {
        "logistic_prob": round(log_prob, 1),
        "knn_prob": round(knn_prob, 1),
        "blended_score": round(blended, 1),
        "deal_value": round(deal_val, 0),
        "tier": tier,
        "playbook": playbook,
        "nearest_leads": nearest_leads,
        "extra_predictions": {
            "random_forest_prob": round(
                float(STATE["rf_clf"].predict_proba(lead_scaled)[0, 1]) * 100.0, 1
            ),
            "gradient_boosting_prob": round(
                float(STATE["gb_clf"].predict_proba(lead_scaled)[0, 1]) * 100.0, 1
            ),
            "random_forest_deal": round(
                max(0.0, float(STATE["rf_reg"].predict(lead_scaled)[0])), 0
            ),
            "gradient_boosting_deal": round(
                max(0.0, float(STATE["gb_reg"].predict(lead_scaled)[0])), 0
            ),
        },
    }


@app.get("/metrics")
def get_metrics():
    return {
        "weights": STATE["weights"],
        "classification_benchmarks": STATE["clf_benchmarks"],
        "regression_benchmarks": STATE["reg_benchmarks"],
        "dataset_summary": {
            "rows": int(len(STATE["df"])),
            "train_rows": int(len(STATE["X_train"])),
            "test_rows": int(len(STATE["df"]) - len(STATE["X_train"])),
            "features": len(FEATURE_COLS),
        },
    }


@app.get("/dataset")
def get_dataset(
    limit: int = Query(50, ge=1, le=800),
    offset: int = Query(0, ge=0, le=799),
):
    df = STATE["df"]
    subset = df.iloc[offset : offset + limit]
    return {
        "total": int(len(df)),
        "offset": offset,
        "limit": limit,
        "rows": subset.to_dict(orient="records"),
    }


@app.get("/dataset/csv")
def download_dataset_csv():
    csv_bytes = STATE["df"].to_csv(index=False).encode("utf-8")
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=leads.csv"},
    )