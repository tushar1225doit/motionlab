FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.6,<3" && python -m pip install --no-cache-dir -r requirements.txt
RUN useradd --create-home motionlab && mkdir models
COPY *.py benchmark.csv ./
COPY .streamlit/config.toml .streamlit/config.toml
COPY samples/ samples/
COPY reports/ reports/
USER motionlab
EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=4s --retries=6 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)"
CMD ["python","-m","streamlit","run","app.py","--server.address=0.0.0.0","--server.port=8501","--server.headless=true"]
