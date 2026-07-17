#!/usr/bin/env bash
# ==============================================================================
# 🚀 AUTOMATED AWS EC2 PRODUCTION DEPLOYMENT SCRIPT
# ==============================================================================
# This script automates system updates, installs Docker/Docker Compose, logs
# into the GitHub Container Registry (GHCR), and boots our production container.
# It is designed to run inside a clean Ubuntu 22.04 LTS instance.
# ==============================================================================

set -euo pipefail

# Configure logging style
LOG_FILE="/var/log/chatbot_deploy.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

log() {
    echo -e "\n[$(date +'%Y-%m-%dT%H:%M:%S')] 🟢 $1"
}

error_handler() {
    echo -e "\n[$(date +'%Y-%m-%dT%H:%M:%S')] ❌ CRITICAL DEPLOYMENT FAILURE on line $1"
    exit 1
}
trap 'error_handler $LINENO' ERR

# ------------------------------------------------------------------------------
# 1. ASSERT USER RUNNING AS ROOT
# ------------------------------------------------------------------------------
if [[ "${EUID}" -ne 0 ]]; then
   echo "This script must be run as root (sudo). Aborting."
   exit 1
fi

# ------------------------------------------------------------------------------
# 2. UPDATE SYSTEM AND INSTALL SYSTEM SHARED LIBRARIES
# ------------------------------------------------------------------------------
log "Step 1: Updating Debian package databases and upgrading system kernels..."
apt-get update -y && apt-get upgrade -y

log "Step 2: Installing critical runtime dependencies (curl, certificates, git)..."
apt-get install -y --no-install-recommends \
    apt-transport-https \
    ca-certificates \
    curl \
    gnupg \
    lsb-release \
    git \
    libgomp1

# ------------------------------------------------------------------------------
# 3. CONFIGURE OFFICIAL DOCKER ENGINE REPOSITORY
# ------------------------------------------------------------------------------
if ! command -v docker &> /dev/null; then
    log "Step 3: Docker not found. Configuring official Docker GPG keys..."
    mkdir -p /etc/apt/keyrings
    curl -fsSL https://download.docker.com/linux/ubuntu/gpg | gpg --dearmor -o /etc/apt/keyrings/docker.gpg

    echo \
      "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu \
      $(lsb_release -cs) stable" | tee /etc/apt/sources.list.d/docker.list > /dev/null

    log "Step 4: Installing stable Docker Engine & Docker Compose CLI Plugin..."
    apt-get update -y
    apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin

    log "Step 5: Starting and enabling Docker service lifecycle..."
    systemctl start docker
    systemctl enable docker
else
    log "Docker is already installed. Skipping Engine configurations."
fi

# ------------------------------------------------------------------------------
# 4. CONFIGURE GHCR LOGIN
# ------------------------------------------------------------------------------
log "Step 6: Asserting GHCR credentials environment variables..."
if [[ -z "${GHCR_USERNAME:-}" || -z "${GHCR_TOKEN:-}" ]]; then
    echo "WARNING: GHCR_USERNAME or GHCR_TOKEN not declared."
    echo "Deployment will attempt to run local code if images are already cached."
else
    log "Logging into GitHub Container Registry (ghcr.io)..."
    echo "${GHCR_TOKEN}" | docker login ghcr.io -u "${GHCR_USERNAME}" --password-stdin
fi

# ------------------------------------------------------------------------------
# 5. RETRIEVE CODE & DEPLOYMENT COMPOSE CONTEXT
# ------------------------------------------------------------------------------
log "Step 7: Configuring production workspace..."
DEPLOY_DIR="/app/chatbot-prod"
mkdir -p "${DEPLOY_DIR}/models"

# In a true deployment, we would pull the active model weights via DVC.
# For local testing, we assert if registry databases exist inside our mounted volume.
if [[ ! -f "${DEPLOY_DIR}/models/registry.db" ]]; then
    log "Model Registry database not found. Creating placeholder directory layout..."
    # Copy host models folder over to secure directory
    if [[ -d "/workspace/models" ]]; then
        cp -r /workspace/models/* "${DEPLOY_DIR}/models/"
    fi
fi

# ------------------------------------------------------------------------------
# 6. RUN THE API VIA DOCKER COMPOSE
# ------------------------------------------------------------------------------
log "Step 8: Constructing docker-compose setup..."
cat << 'EOF' > "${DEPLOY_DIR}/docker-compose.yml"
version: '3.8'

services:
  chatbot-nlp-api:
    image: ghcr.io/hudson-paul-bunga/chatbot-nlp-api:latest
    container_name: pinnacle_chatbot_service
    ports:
      - "8000:8000"
    environment:
      - PORT=8000
      - LOG_LEVEL=info
    restart: unless-stopped
    volumes:
      - ./models:/app/models
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 5s
      retries: 3
      start_period: 5s
EOF

log "Step 9: Pulling latest container and executing docker compose up..."
cd "${DEPLOY_DIR}"
# If credentials were provided, pull latest build. Otherwise launch existing
if [[ -n "${GHCR_TOKEN:-}" ]]; then
    docker compose pull
fi
docker compose up -d --remove-orphans

# ------------------------------------------------------------------------------
# 7. PROACTIVE HEALTH AND SLA DIAGNOSTICS
# ------------------------------------------------------------------------------
log "Step 10: Running post-deployment health check asserts..."
HEALTH_URL="http://localhost:8000/health"
MAX_RETRIES=12
RETRY_INTERVAL=5

for ((i=1; i<=MAX_RETRIES; i++)); do
    log "Checking API status (Attempt $i/$MAX_RETRIES)..."
    if curl -s -f "${HEALTH_URL}" > /dev/null; then
        log "🚀 SUCCESS: Chatbot NLP API is live, healthy, and serving predictions!"
        curl -s "${HEALTH_URL}"
        exit 0
    fi
    sleep "${RETRY_INTERVAL}"
done

echo "❌ ERROR: Healthcheck timed out. Production API failed to achieve running state."
docker compose logs
exit 1
