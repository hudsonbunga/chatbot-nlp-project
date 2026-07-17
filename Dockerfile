# ==========================================
# STAGE 1: Dependency builder environment
# ==========================================
FROM python:3.12-slim AS builder

# Prevent python from writing bytecode (.pyc) inside the layer cache
# and turn off pip caching to keep image layers thin and light
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

# Install system libraries necessary for compiling scientific packages (like XGBoost or SciPy)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy our requirements file to leverage layer caching during rebuilds
COPY requirements.txt .

# Install dependencies into global site-packages
RUN pip install --upgrade pip && \
    pip install --default-timeout=1000 -r requirements.txt


# ==========================================
# STAGE 2: Lightweight runtime environment
# ==========================================
FROM python:3.12-slim AS runner

# Establish system environments
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

# Install runtime shared libraries required by scientific models (e.g. OpenMP for multi-threaded XGBoost trees)
# and curl for healthy service status checks
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy the exact pre-compiled python packages from the builder stage
# This guarantees that build tools and GCC compilers are left behind in the discarded stage
COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Create a locked, non-root system user to securely isolate our server execution
RUN adduser --disabled-password --gecos "" appuser && \
    chown -R appuser:appuser /app

# Copy application directories into the context, maintaining owner boundaries
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser deployment/ ./deployment/
COPY --chown=appuser:appuser models/ ./models/
COPY --chown=appuser:appuser configs/ ./configs/

# Expose server port to the container network
EXPOSE 8000

# Downgrade permissions to secure non-root context
USER appuser

# Healthcheck configuration to monitor server state
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

# Launch the FastAPI app utilizing production-grade uvicorn server mapping
CMD ["uvicorn", "deployment.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
