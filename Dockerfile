FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2 \
    TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 \
    GRADIO_SERVER_NAME=0.0.0.0 PORT=7860
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd -m -u 10001 appuser
COPY --chown=appuser:appuser . .
USER appuser
EXPOSE 7860
CMD ["python", "app.py"]
