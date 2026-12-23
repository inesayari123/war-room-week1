
# ==========================================
# STAGE 1: BUILDER
# ==========================================
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install uv
RUN pip install --no-cache-dir uv==0.1.10

# Create virtual environment
RUN uv venv /app/.venv

# Activate virtual environment for uv
ENV VIRTUAL_ENV=/app/.venv
ENV PATH="/app/.venv/bin:$PATH"

# Copy dependencies
COPY requirements.txt .

# Install dependencies
RUN uv pip install -r requirements.txt


# ==========================================
# STAGE 2: RUNTIME
# ==========================================
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Install runtime dependencies and create non-root user
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/* && \
    useradd --create-home appuser

# Copy virtual environment with correct ownership
COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv

# Copy application source code
COPY --chown=appuser:appuser src/ ./src/

# Create artifacts directory
RUN mkdir -p /app/artifacts && \
    chown appuser:appuser /app/artifacts

# Run as non-root user
USER appuser

# Start the training pipeline
CMD ["python", "src/train.py"]