# Builds the C++ engine and serves the website.
# Works on Hugging Face Spaces (port 7860) and Render (sets $PORT).
FROM python:3.11-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential cmake \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN pip install --no-cache-dir . \
 && python -c "import lob; print('Engine:', lob.BACKEND)"

ENV PORT=7860
EXPOSE 7860
CMD streamlit run app/streamlit_app.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true
