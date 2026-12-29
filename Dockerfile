FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app/src \
    GRADIO_ANALYTICS_ENABLED=False \
    TMPDIR=/dev/shm GRADIO_TEMP_DIR=/dev/shm/gradio \
    HOME=/home/app
# TMPDIR and GRADIO_TEMP_DIR are in RAM, so an upload never reaches the disk.

RUN useradd --create-home --uid 1000 app
WORKDIR /app
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY src ./src
COPY configs/app.yaml configs/classical.yaml ./configs/
COPY results/classical_localiser.json results/classical_thresholds.json ./results/
# weights/ is not in git: see docs/DEPLOY.md.
COPY weights ./weights

USER app
EXPOSE 7860
CMD ["uvicorn", "anpr.serve.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "7860"]
