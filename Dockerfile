FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir -r requirements.txt

COPY ml_engine.py backend.py app.py ./
COPY .streamlit ./.streamlit

EXPOSE 8000 8501

CMD ["sh", "-c", "uvicorn backend:app --host 0.0.0.0 --port 8000 & sleep 2 && streamlit run app.py --server.port 8501 --server.address 0.0.0.0"]