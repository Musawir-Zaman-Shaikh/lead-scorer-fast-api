# Smart Lead & Outreach Prioritization

Machine learning project with a FastAPI backend, Streamlit frontend, automated tests, Docker support, and CI workflow.

## Project Structure
- `app.py` — Streamlit frontend UI
- `backend.py` — FastAPI backend API (`GET /`, `POST /predict`)
- `ml_engine.py` — ML training/prediction engine
- `linear.py` / `linear.png` — Dataset generation / linear modeling & visual output
- `main.py` — Standalone script/entrypoint
- `tests/` — Automated pytest test suite
- `Dockerfile` — Container setup
- `.github/` — GitHub Actions CI workflow
- `requirements.txt` — Python dependencies

## Setup
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run Locally
**Terminal 1 — Backend (FastAPI):**
```bash
uvicorn backend:app --reload
```
Interactive API docs: `http://127.0.0.1:8000/docs`

**Terminal 2 — Frontend (Streamlit):**
```bash
streamlit run app.py
```

## Run Tests
```bash
pytest
```

## Run with Docker
```bash
docker build -t lead-scoring-app .
docker run -p 8000:8000 lead-scoring-app
docker ps               # show running container
docker stop lead-app    # stop it cleanly
docker start lead-app   # start it again instantly (no rebuild needed!)
docker rm -f lead-app   # remove container if you want to recreate it
```

## Environment Variables
Copy `.env.example` to `.env` if you need to override defaults such as `API_URL`.
*(Never commit `.env` with real secrets to GitHub.)*