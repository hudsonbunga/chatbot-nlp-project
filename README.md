# 🤖 Production-Grade Chatbot NLP Intent Classification & MLOps Pipeline

Welcome to the definitive system documentation and master repository for the **Pinnacle Labs Data Science Internship Project**. 

Designed and engineered by **Hudson Paul Bunga** during an intensive, immersive one-month program (commencing July 6, 2026), this project establishes an industry-standard, end-to-end Machine Learning Operations (MLOps) pipeline. It moves from initial business modeling to a fully versioned, tested, and containerized FastAPI service deployed with automated CI/CD and statistical drift monitoring.

This documentation serves as both a **technical blueprint** for software architects and an **installation/user guide** for developers and mentors.

---

## 🗺️ System Architecture Diagram

The diagram below maps the complete data flow, training loop, promotion registry, service deployment, automated CI/CD, and offline statistical drift monitoring layers of our system:

```text
                               +-------------------+
                               |   tickets.csv     |  <-- Raw E-Commerce support ticket source
                               +---------+---------+
                                         |
                                         v
                            +------------+------------+
                            |  Stratified Train/Test  |  <-- 80/20 Leakage-Free Stratified Split
                            +------------+------------+
                                         |
                            +------------+------------+
                            |   Feature Union Pipeline|  <-- Custom Cleaner + TF-IDF Union + Metadata
                            +------------+------------+
                                         |
                                         v
                            +------------+------------+
                            | XGBoost Intent Classifier| <-- Model Training (Class Weighted & Optuna Tuned)
                            +------------+------------+
                                         |
                                         v
                            +------------+------------+
                            |    Model Registry       |  <-- registry.db (SQLite) & Versioning (Vault v1.0.0)
                            +------------+------------+
                                         |
                  +----------------------+----------------------+
                  |                                             |
                  v                                             v
         +--------+--------+                           +--------+--------+
         |   FastAPI API   | <-- Lifespan singleton    | Evidently-style | <-- Statistical Drift Engine
         |  Uvicorn Port   |    cached prediction      |  Data Monitor   |     (KS-Test + PSI)
         +--------+--------+                           +--------+--------+
                  |                                             |
                  v                                             v
         +--------+--------+                           +--------+--------+
         |  Docker Image   |                           |  Drift Report   | <-- PNG & JSON summary metrics
         | Slim Multi-Stage|                           +-----------------+
         +--------+--------+
                  |
                  v
         +--------+--------+
         | GitHub Actions  | <-- CI/CD Workflow (Lints -> Pytest -> Docker Build -> GHCR push)
         |  & AWS EC2      |
         +-----------------+
```

---

## 📁 Repository Directory Structure

Our workspace strictly follows the professional **Cookiecutter Data Science** scaffolding principles to isolate configurations, source logic, pipeline scripts, artifacts, and build reports:

```text
├── .github/
│   └── workflows/
│       └── ci_cd_pipeline.yml         # GitHub Actions 3-stage CI/CD pipeline (Lint -> Test -> Build)
├── .dockerignore                      # Context exclusions to minimize Docker image bloat
├── .gitignore                         # System configurations preventing data and credential leaks
├── Dockerfile                         # Security-hardened, multi-stage, non-root runner build
├── docker-compose.yml                 # Simplified local container orchestration and volume mapping
├── requirements.txt                   # Comprehensive, pinned project library dependencies
├── README.md                          # Master system architecture and documentation guide
├── configs/
│   ├── best_xgb_params.yaml           # YAML configurations storing Bayesian-tuned tree bounds
│   └── dvc_workflow_brief.md          # Developer CLI guide for DVC operations
├── data/
│   ├── raw/
│   │   ├── tickets.csv                # Raw generated customer support queries
│   │   └── tickets.csv.dvc            # 1KB DVC pointer tracking raw dataset hashes
│   └── processed/                     # Stratified training/testing splits and processed targets
├── models/
│   ├── registry.db                    # Relational SQLite Model Registry tracking deployments
│   ├── xgb_intent_model.json.dvc      # 1KB DVC pointer tracking trained model weights
│   └── vault/                         # Permanent version-controlled storage for registered models
│       └── Customer_Support_Intent_Classifier/
│           └── v1.0.0/                # Isolated release v1.0.0 assets
│               ├── xgb_intent_model.json
│               ├── feature_pipeline.joblib
│               └── label_encoder.joblib
├── src/                               # Modular application source code package
│   ├── features/
│   │   ├── preprocess.py              # Custom negation-preserving TextCleaner transformer
│   │   └── build_features.py          # Custom syntactic/lexical TextMetadataExtractor
│   ├── models/
│   │   ├── train_model.py             # Class-weighted, model training script
│   │   ├── tune_model.py              # Cross-validated, Bayesian Optuna parameter search
│   │   ├── evaluate_model.py          # Performance metrics, heatmaps, and threshold curves
│   │   ├── explain_model.py           # Custom local perturbation-based text explainer (LIME)
│   │   ├── fairness_audit.py          # Responsible AI disparate impact auditor
│   │   ├── tracker.py                 # SQLite-backed local experiment tracking engine
│   │   ├── register_model.py          # Relational Model Registry lifecycles manager
│   │   └── monitor.py                 # Offline data and concept drift statistics engine
├── notebooks/                         # Execution runners executing modular source components
│   ├── eda_runner.py                  # Phase 3: Exploratory Data Analysis execution
│   ├── preprocess_runner.py           # Phase 4: Preprocessing split execution
│   ├── feature_engineering_runner.py  # Phase 5: Feature Engineering execution
│   ├── hyperparameter_tuning_runner.py # Phase 7: Param search execution
│   ├── evaluation_runner.py           # Phase 8: Comprehensive test set evaluator
│   ├── explainability_runner.py       # Phase 9: Local LIME word attributions runner
│   ├── fairness_runner.py             # Phase 10: Algorithmic bias and subgroup auditor
│   ├── experiment_runner.py           # Phase 11: 3-trial experiment tracking compiler
│   ├── versioning_runner.py           # Phase 12: Simulated DVC setup and SQLite model registration
│   ├── testing_runner.py              # Phase 13: 10-assertion Pytest automation executor
│   ├── api_runner.py                  # Phase 14: FastAPI integration testing suite
│   └── monitoring_runner.py           # Phase 18: Drift injector and statistical analyzer
├── tests/
│   └── test_chatbot.py                # Pytest-compatible Unit, Integration, and Behavioral tests
├── deployment/
│   ├── api/
│   │   ├── main.py                    # Non-blocking, lifespan-cached FastAPI app
│   │   └── schemas.py                 # Strict request/response Pydantic validation contracts
│   └── deploy.sh                      # Idempotent production cloud server provisioning script
└── reports/                           # Output metrics, markdown dashboards, and PNG plots
    ├── figures/
    │   ├── confusion_matrix.png       # Visual True vs Predicted intent counts heatmap
    │   ├── precision_recall_curves.png # Multi-class One-vs-Rest Precision-Recall curves
    │   ├── word_attributions.png      # Horizontal bar chart visualizing LIME word attributions
    │   ├── fairness_metrics.png       # Bar chart comparing subgroup accuracy and F1 scores
    │   └── data_drift_analysis.png    # KDE distribution comparisons for drift detection
    ├── eda_health_summary.json        # Dataset health logs (missing values, duplicates)
    ├── preprocessing_summary.json     # Split ratios and vocab sizes
    ├── feature_engineering_summary.json # Vector dimensions and metadata lists
    ├── hyperparameter_tuning_summary.json # Optuna parameter search iterations log
    ├── model_training_summary.json    # Baseline model classification metrics
    ├── model_evaluation_summary.json  # Comprehensive test-set performance metrics
    ├── explainability_summary.json    # Compiled word-level local attribution values
    ├── fairness_summary.json          # Disparate impact ratios and demographic gaps
    ├── experiment_comparison_report.md # Markdown comparison dashboard for tracked trials
    ├── experiment_comparison_summary.json # Tracked trials parameter/metrics log
    ├── model_versioning_summary.json  # SQL-backed local model registry audit log
    ├── testing_summary.json           # Pytest execution durations and result counts
    ├── api_integration_summary.json   # Swagger schemas integration tests output log
    ├── model_deployment_summary.json  # Docker Compose and AWS host variables log
    └── model_drift_summary.json       # Kolmogorov-Smirnov and PSI metrics logs
```

---

## ⚡ Quick Start: How to Execute This Project

Here is the complete step-by-step guide on how to execute and run this project, from launching the full MLOps pipeline to interacting with the chatbot client.

### **Option 1: 🐳 Easiest & Fastest Way — Docker Compose (All-in-One)**

If you have Docker Desktop running, you can spin up the complete API service, model registry, and dependencies in one containerized command:

1. **Build and start the container in the background:**
   ```bash
   docker compose up -d --build
   ```
2. **Access the Web Services:**
   - **Interactive API Documentation (Swagger UI):** Open `http://localhost:8000/docs` in your browser to test live inference requests.
   - **Health Check Endpoint:** `http://localhost:8000/health`
3. **Inspect Logs or Stop the Service:**
   ```bash
   docker compose logs -f
   docker compose down
   ```

### **Option 2: 🐍 Run Locally with Python & Virtual Environment**

If you prefer running directly on your host machine:

#### **1. Activate Virtual Environment & Install Dependencies**
```bash
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

#### **2. Seed the Dataset & Train the Model Assets**
Run the master rebuild script to generate the synthetic dataset, execute preprocessing & feature engineering pipelines, train the XGBoost classifier, and register the model weights in SQLite:
```bash
python scratch/rebuild_all_assets.py
```
> [!TIP]
> This generates/populates the model weights in `models/vault/` and updates `models/registry.db`.

#### **3. Launch the FastAPI Backend Server**
Start the production Uvicorn ASGI server:
```bash
uvicorn deployment.api.main:app --host 0.0.0.0 --port 8000 --reload
```
- The API is now live at `http://localhost:8000`.

#### **4. Talk to the Chatbot Client (Interactive CLI)**
Open a **new terminal window** (while Uvicorn is running) and launch the interactive chatbot client:
```bash
python chatbot_cli.py
```
- Type any customer support query (e.g., *"where is my order?"* or *"I need a refund"*) to get instant real-time intent predictions and confidence scores.

### **Option 3: 🧪 Execute Specific MLOps Phase Runners & Tests**

The codebase is organized into modular MLOps execution scripts located in the `notebooks/` directory. You can execute any phase individually from your terminal:

| Phase / Task | Command | Description |
| :--- | :--- | :--- |
| **Full Unit/Integration Tests** | `pytest -v` | Runs the 10-assertion test suite in `tests/test_chatbot.py` |
| **Exploratory Data Analysis** | `python notebooks/eda_runner.py` | Validates dataset health, missing values, and intent distributions |
| **Preprocessing & Splits** | `python notebooks/preprocess_runner.py` | Creates stratified 80/20 splits and clean text tokens |
| **Feature Engineering** | `python notebooks/feature_engineering_runner.py` | Builds custom TF-IDF + metadata feature vectors |
| **Hyperparameter Tuning** | `python notebooks/hyperparameter_tuning_runner.py` | Runs Bayesian Optuna parameter search |
| **Model Evaluation** | `python notebooks/evaluation_runner.py` | Computes test-set metrics and confusion matrices |
| **Explainability (LIME)** | `python notebooks/explainability_runner.py` | Generates word-level local attribution values |
| **Fairness & Bias Audit** | `python notebooks/fairness_runner.py` | Audits demographic parity and disparate impact ratios |
| **Experiment Tracking** | `python notebooks/experiment_runner.py` | Compares multi-trial experiments in SQLite |
| **Model Registry & DVC** | `python notebooks/versioning_runner.py` | Manages model releases and DVC tracking pointers |
| **Drift Monitoring** | `python notebooks/monitoring_runner.py` | Simulates drift and computes KS-Test/PSI statistics |

---

## 🚀 Installation & Local Setup Guide

Follow these steps to configure your local system environment and spin up the chatbot API on your machine:

### **1. Prerequisites**
*   **Python:** Version 3.12 or higher.
*   **Docker:** Docker Desktop installed and running.
*   **System Shared Libraries:** Linux systems require `libgomp1` (OpenMP) to run multi-threaded XGBoost algorithms.
    ```bash
    sudo apt-get update && sudo apt-get install -y libgomp1
    ```

### **2. Environment Configuration**
Clone the repository and initialize your isolated python virtual environment:
```bash
# Clone the repository
git clone https://github.com/hudson-paul-bunga/chatbot-nlp-api.git
cd chatbot-nlp-api

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate

# Upgrade pip and install standard dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### **3. Seeding the Local Database & Training**
Build the workspace directory, generate the mock dataset, compile the pipelines, train our optimized classifier, and register it inside the Model Registry database:
```bash
python scratch/rebuild_all_assets.py
```

### **4. Launching the FastAPI Web Service**
Start the production-ready ASGI web server locally:
```bash
uvicorn deployment.api.main:app --host 0.0.0.0 --port 8000 --reload
```
*   **Interactive API Documentation:** Open `http://localhost:8000/docs` in your browser to inspect and run live test payloads using the interactive **Swagger UI**!
*   **System Health Check:** Check the operational health of memory cached singletons at `http://localhost:8000/health`.

### **5. Running via Docker Compose**
Package the entire API, SQL registries, model weights, and dependencies inside our multi-stage, non-root isolated container:
```bash
# Build and boot container service in background
docker compose up -d --build

# Inspect running logs
docker compose logs -f

# Shut down container services
docker compose down
```

---

## 🛠️ Developer Command Line Reference

Execute modular tasks, search parameter spaces, trigger testing pipelines, or run drift audits using these standard terminal scripts:

### **Hyperparameter Optimization Search**
To run our 3-fold Stratified cross-validated Bayesian parameter search (15 search iterations) and update `configs/best_xgb_params.yaml`:
```bash
python notebooks/hyperparameter_tuning_runner.py
```

### **Run End-to-End Evaluation**
To evaluate the active Model Registry Production model version on unseen test folds, outputting metrics summaries and static PNG plots (`confusion_matrix.png`, `precision_recall_curves.png`):
```bash
python notebooks/evaluation_runner.py
```

### **Local Explainability Audit (LIME)**
To run local perturbation-based text attributions over standard support ticket templates, saving horizontal attribution plots (`word_attributions.png`):
```bash
python notebooks/explainability_runner.py
```

### **Fairness & Algorithmic Bias Checks**
To audit disparate impact ratios ($DIR$), check equal opportunity recall differences, and track demographic confidence parity differences across linguistic subgroups (Standard English vs. Informal Dialects):
```bash
python notebooks/fairness_runner.py
```

### **Run automated Testing Suite**
To execute our 10-point Pytest integration assertions verifying text cleaning, metadata scaling, prediction borders, and empty/null parameters handling:
```bash
python notebooks/testing_runner.py
```

### **Run Statistical Drift Diagnostics**
To simulate production traffic drift (informal shortcuts, delivery ticket volume spikes, and out-of-domain spam) and calculate Kolmogorov-Smirnov (KS) feature drift and categorical Population Stability Index (PSI):
```bash
python notebooks/monitoring_runner.py
```

---

## 🔌 API Route Reference Specification

The Chatbot API exposes the following endpoints to client applications:

### **1. GET `/health`**
Validates that the web server is operational and confirms that the heavy model weights and feature pipelines are cached inside memory buffers as global singletons.
*   **Response (200 OK):**
    ```json
    {
        "status": "healthy",
        "model_loaded": true,
        "model_version": "v1.0.0"
    }
    ```

### **2. POST `/predict`**
Accepts a raw text ticket, validates input boundaries (1 to 500 characters), cleans text, runs hybrid TF-IDF metadata vectorizations, evaluates tree paths, and returns the predicted intent classification.
*   **Request Schema:**
    ```json
    {
        "text": "I forgot my password, how do I reset it?"
    }
    ```
*   **Response Payload (200 OK):**
    ```json
    {
        "intent": "password_reset",
        "confidence": 0.8829,
        "timestamp": "2026-07-17T08:25:24.715965Z",
        "model_version": "v1.0.0"
    }
    ```
*   *Note on SLA Fallback Safety:* If model confidence falls below our **60% Operating Point Threshold**, the API automatically intercepts predictions, overrides classifications, and returns `human_agent` with an active logger alert to protect client customer satisfaction.

### **3. POST `/predict/batch`**
Vectorizes and processes multiple text queries concurrently in a highly optimized batched pipeline, returning ordered classification predictions.
*   **Request Schema:**
    ```json
    {
        "queries": [
            {"text": "forgot pwd help"},
            {"text": "refund my charge please"},
            {"text": "agent please"}
        ]
    }
    ```
*   **Response Payload (200 OK):**
    ```json
    {
        "predictions": [
            {
                "intent": "password_reset",
                "confidence": 0.8829,
                "timestamp": "2026-07-17T08:25:24.747052Z",
                "model_version": "v1.0.0"
            },
            {
                "intent": "refund_request",
                "confidence": 0.8829,
                "timestamp": "2026-07-17T08:25:24.747109Z",
                "model_version": "v1.0.0"
            },
            {
                "intent": "human_agent",
                "confidence": 0.8804,
                "timestamp": "2026-07-17T08:25:24.747134Z",
                "model_version": "v1.0.0"
            }
        ]
    }
    ```

---

## 🛡️ Applied MLOps Best Practices

*   **Defensive Leakage Boundaries:** All vectorizer vocabularies and standard scaler parameters are strictly computed over the training partition of cross-validation folds, keeping our testing splits entirely isolated.
*   **Algorithmic Class Imbalance Correction:** We completely bypass the risk of text-based SMOTE distortions, utilizing calculated inverse proportional sample weights during XGBoost fitting to maintain high classification sensitivity for rare intent classes.
*   **Secure Model Serialization:** XGBoost weights are saved in their native `.json` layout to protect production systems from execution exploits associated with generic Python serialization engines.
*   **Non-Root Container Hardening:** Docker images run on-top of optimized `slim` base environments, and dropping root execution permissions to our secure user account (`appuser`) shields host clusters from potential security risks.
*   **Asynchronous Confidence Fallbacks:** By routing low-confidence predictions to a human agent, the API guarantees that confused model states or gibberish inputs are elegantly resolved.
*   **Offline Statistical Audits:** We monitor operational health by tracking statistical input indicators (KS-Test on length profiles) and output distributions stability (PSI metrics), avoiding the need for immediate production labeling.

---

## 🏆 Key Internship Milestones & Timeline
*   **July 5, 2026:** Task sheet released and project scope authorized.
*   **July 6, 2026:** Internship officially commenced.
*   **July 26, 2026:** Submission form opened.
*   **August 5, 2026:** Submission deadline (Project completed, tested, documented, and packaged!).
*   **August 12, 2026:** Verified Graduation Certification issued.

---

*Project developed in accordance with FAANG engineering standards and Pinnacle Labs deployment SLAs.*
