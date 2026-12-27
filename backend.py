import os

from dotenv import load_dotenv
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field

from ml_engine import FEATURE_COLS, build_pipeline, learn_from_lead, score_lead

load_dotenv()

API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "8000"))
ENVIRONMENT = os.getenv("ENVIRONMENT", "development")
INITIAL_DATASET_ROWS = int(os.getenv("INITIAL_DATASET_ROWS", "800"))
DATASET_SEED = int(os.getenv("DATASET_SEED", "42"))

raw_origins = os.getenv("CORS_ORIGINS", "*")
CORS_ORIGINS = [origin.strip() for origin in raw_origins.split(",") if origin.strip()] or ["*"]

STATE = build_pipeline(n_samples=INITIAL_DATASET_ROWS, seed=DATASET_SEED)

app = FastAPI(
    title="Smart Lead & Outreach Priority Scorer API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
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


class LearnLeadInput(BaseModel):
    company_size: int = Field(120, ge=5, le=300)
    website_visits: int = Field(11, ge=0, le=20)
    email_opens: int = Field(6, ge=0, le=10)
    response_hours: float = Field(12.0, ge=0.5, le=96.0)
    industry_fit: int = Field(4, ge=1, le=5)
    scope_complexity: int = Field(3, ge=1, le=4)
    converted: int = Field(1, ge=0, le=1)
    deal_value: float = Field(25000.0, ge=2500.0)


@app.get("/")
def health_check():
    return {
        "status": "ok",
        "service": "Smart Lead & Outreach Priority Scorer API",
        "environment": ENVIRONMENT,
        "dataset_rows": int(len(STATE["df"])),
        "initial_rows": INITIAL_DATASET_ROWS,
    }


@app.post("/predict")
def predict_lead(lead: LeadInput):
    lead_data = {col: getattr(lead, col) for col in FEATURE_COLS}
    return score_lead(STATE, lead_data, logistic_weight=lead.logistic_weight)


@app.post("/learn")
def teach_agent(record: LearnLeadInput):
    global STATE
    STATE = learn_from_lead(STATE, record.model_dump())
    return {
        "status": "retrained",
        "total_rows": int(len(STATE["df"])),
        "classification_benchmarks": STATE["clf_benchmarks"],
        "regression_benchmarks": STATE["reg_benchmarks"],
    }


@app.post("/reset")
def reset_agent():
    global STATE
    STATE = build_pipeline(n_samples=INITIAL_DATASET_ROWS, seed=DATASET_SEED)
    return {
        "status": "reset",
        "total_rows": int(len(STATE["df"])),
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
    limit: int = Query(50, ge=1, le=5000),
    offset: int = Query(0, ge=0),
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


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend:app",
        host=API_HOST,
        port=API_PORT,
        reload=(ENVIRONMENT == "development"),
    )