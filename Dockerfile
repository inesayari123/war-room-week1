
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dépendance système nécessaire à XGBoost
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

# Créer un utilisateur non-root
RUN useradd --create-home appuser

# Installer les dépendances Python
COPY requirements.txt constraints.txt ./

RUN python -m pip install --upgrade pip && \
    python -m pip install -r requirements.txt -c constraints.txt

# Copier le code source
COPY src/ ./src/

RUN mkdir -p /app/data /app/artifacts /app/mlflow && \
    chown -R appuser:appuser /app

USER appuser

# Lancer l'entraînement
CMD ["python", "-m", "src.train"]
