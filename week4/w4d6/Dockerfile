# Dockerfile for the Week 4 Titanic survival API (Day 4 app).
# Build from the repo root:
#   docker build -t titanic-api:week4 -f week4/w4d6/Dockerfile .

FROM python:3.14-slim

WORKDIR /app

# Install runtime dependencies only.
COPY week4/w4d6/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the saved model artifact and the Day 4 FastAPI app.
COPY practice_project/titanic_model.pkl ./practice_project/titanic_model.pkl
COPY week4/w4d4/app.py ./app.py

# The shared practice module is expected to be mounted at /app/practice_project
# or copied into the image. For local dev, mount the repo root as a volume.
ENV MODEL_PATH=/app/practice_project/titanic_model.pkl
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
