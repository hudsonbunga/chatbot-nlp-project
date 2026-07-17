# ☁️ AWS EC2 PRODUCTION DEPLOYMENT & NETWORKING GUIDE

**Target Environment:** AWS Elastic Compute Cloud (EC2)  
**Host Operating System:** Ubuntu 22.04 LTS (HVM)  
**SLA Target Bounds:** Network Routing < 15ms | Inference Latency < 50ms  

This document serves as your step-by-step production runbook to provision cloud servers, establish strict security parameters, configure DNS, and run containerized services using our verified MLOps deployment scripts.

---

## 🔒 1. Security Group Configuration (Cloud Firewall)
To protect your instance from malicious scans and DDoS exploits, you must configure your **AWS Security Group** strictly under the **Principle of Least Privilege**:

| Rule Type | Port Range | Protocol | Source Filter | Purpose |
| :--- | :---: | :---: | :--- | :--- |
| **Inbound** | `22` | TCP | `Your IP Only` (`X.X.X.X/32`) | Secure SSH Remote Administration |
| **Inbound** | `8000` | TCP | `Anywhere` (`0.0.0.0/0`) | Expose FastAPI Inference Routes to Clients |
| **Inbound** | `80` / `443` | TCP | `Anywhere` (`0.0.0.0/0`) | Standard HTTP/HTTPS Web Traffic Routing |
| **Outbound** | `All` | All | `0.0.0.0/0` | Allow Container Updates & S3 Registry pulls |

---

## 🖥️ 2. Provisioning & SSH Access
1. Launch an **EC2 t2.micro** or **t3.micro** (Free-Tier Eligible) using **Ubuntu 22.04 LTS** as the base AMI.
2. Select your Security Group and download your private SSH keypair PEM file (e.g., `chatbot-key.pem`).
3. Set tight permission bounds on your key (required by SSH clients):
   ```bash
   chmod 400 chatbot-key.pem
   ```
4. Connect to your instance using SSH:
   ```bash
   ssh -i "chatbot-key.pem" ubuntu@your-aws-ec2-public-ip
   ```

---

## 🚀 3. Continuous Deployment execution
Once connected to the AWS virtual shell, run our automated continuous deployment setup script:

```bash
# 1. Pull the automated deployment script directly from your synced repository
curl -fsSL https://raw.githubusercontent.com/hudson-paul-bunga/chatbot-nlp-project/main/deployment/deploy.sh -o deploy.sh

# 2. Make the script executable
chmod +x deploy.sh

# 3. Export your GitHub Container Registry credentials so Docker can pull your secure private build
export GHCR_USERNAME="hudson-paul-bunga"
export GHCR_TOKEN="ghp_your_secure_personal_access_token_here"

# 4. Run the automated setup and service boot sequence as root
sudo -E ./deploy.sh
```

---

## 🛠️ 4. Key Management Commands (Day-2 Operations)
Use these standard Docker command line structures inside your EC2 terminal to monitor and manage your live server:

### A. View Active Service Logs
```bash
cd /app/chatbot-prod
docker compose logs -f --tail=100
```

### B. Hot-Swap Model Registry States
If your weekly monitoring loop triggers a retraining alert, update your Model Registry binary files locally inside the `/app/chatbot-prod/models/` volume on the host, and restart Uvicorn dynamically with zero image rebuild:
```bash
cd /app/chatbot-prod
docker compose restart
```

### C. Verify Live HTTP Endpoint Health
```bash
curl -i http://localhost:8000/health
```
This should output:
```http
HTTP/1.1 200 OK
content-length: 53
content-type: application/json

{"status":"healthy","model_loaded":true,"model_version":"v1.0.0"}
```
