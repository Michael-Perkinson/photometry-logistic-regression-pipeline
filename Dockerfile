FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY photometry_pipeline ./photometry_pipeline

RUN python -m pip install --no-cache-dir .

COPY main.py ./main.py
COPY data ./data

ENTRYPOINT ["python", "main.py"]
