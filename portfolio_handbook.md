# 🎓 Phase 20: Professional Career Portfolio Handbook
**Candidate:** Hudson Paul Bunga  
**Company:** Pinnacle Labs Pvt Ltd [247]  
**Internship Role:** Data Science Intern [247, 248]  
**Project:** Enterprise-Grade Chatbot with Automated MLOps Pipeline  
**Internship Duration:** July 6, 2026 – August 5, 2026 (Certification: August 12, 2026) [247, 249]

---

## 📂 1. GitHub Repository Blueprint

A clean, production-ready directory structure is the first thing a technical recruiter or hiring manager reviews. Below is our fully-implemented repository layout following **Cookiecutter Data Science** and **FAANG-grade MLOps standards**, complete with descriptions of what each file handles.

```text
pinnacle-chatbot-mlops/
├── .github/
│   └── workflows/
│       └── ci_cd_pipeline.yml         # GitHub Actions 3-stage automation script (Lint -> Test -> Build & Push)
├── .dockerignore                      # Context exclusion rules to prevent image bloat (ignores data/, venv/)
├── .gitignore                         # Standard git rules (ensures heavy binary datasets and models never touch Git)
├── Dockerfile                         # Hardened multi-stage build script (builder -> non-root runner stage)
├── docker-compose.yml                 # Local container orchestrator with volume mounting for hot-swapping
├── requirements.txt                   # Production-pinned Python libraries (FastAPI, XGBoost, Scikit-Learn)
├── README.md                          # Comprehensive senior-level project technical specification & handoff
├── configs/
│   ├── best_xgb_params.yaml           # YAML storage config for tuned Bayesian tree hyperparameter boundaries
│   └── dvc_workflow_brief.md          # Multi-developer guide for cloud-based data/model version pulling
├── deployment/
│   ├── deploy.sh                      # Idempotent Linux terminal automation script for AWS EC2 instance setups
│   └── api/
│       ├── __init__.py
│       ├── main.py                    # Asynchronous FastAPI router with lifespan singleton model loader
│       └── schemas.py                 # Strict Pydantic input/output validation data contracts (0-500 chars limit)
├── src/
│   ├── __init__.py
│   ├── features/
│   │   ├── __init__.py
│   │   ├── preprocess.py              # Custom, negation-preserving TextCleaner scikit-learn transformer
│   │   └── build_features.py          # Custom, scaled TextMetadataExtractor (extracts syntactic/lexical features)
│   └── models/
│       ├── __init__.py
│       ├── train_model.py             # Class-weighted, native-export XGBoost training pipeline
│       ├── tune_model.py              # Bayesian-optimization hyperparameter tuning framework via Optuna
│       ├── evaluate_model.py          # Post-training evaluation suite mapping precision, recall, and PR-AUC
│       ├── explain_model.py           # Zero-dependency, local perturbation-based local word attribution (LIME)
│       ├── monitor.py                 # Statistical drift detector tracking input KS-tests and output PSI metrics
│       └── register_model.py          # Relational SQLite Model Registry ledger governing version-control stages
├── tests/
│   ├── .gitkeep
│   └── test_chatbot.py                # Pytest suite running Unit, Integration, and directional Behavioral tests
├── data/
│   ├── raw/
│   │   ├── tickets.csv                # Raw generated customer query dataset (DVC-tracked)
│   │   └── tickets.csv.dvc            # 1KB DVC pointer file representing raw dataset version
│   └── processed/
│       ├── train_split.csv            # Leakage-free stratified training split
│       ├── test_split.csv             # Leakage-free stratified evaluation split
├── models/
│   ├── registry.db                    # Active SQLite model database ledger
│   ├── xgb_intent_model.json.dvc      # 1KB DVC pointer file representing active trained model weights
│   └── vault/                         # Permanent version-controlled storage cache
│       └── Customer_Support_Intent_Classifier/
│           └── v1.0.0/
│               ├── xgb_intent_model.json
│               ├── feature_pipeline.joblib
│               └── label_encoder.joblib
└── reports/
    ├── eda_health_summary.json        # Data distribution, null values, and imbalance counts
    ├── preprocessing_summary.json     # Preprocessing statistics and token vocabulary count
    ├── feature_engineering_summary.json # Vectorized feature shape arrays
    ├── model_training_summary.json    # Baseline evaluation classifications
    ├── hyperparameter_tuning_summary.json # Bayesian optimization search metrics
    ├── model_evaluation_summary.json  # Precision, recall, and threshold tuning curves
    ├── explainability_summary.json    # Local perturbation coefficients
    ├── fairness_summary.json          # Disparate Impact and Equal Opportunity statistics
    ├── testing_summary.json           # Green automated pytest results
    ├── api_integration_summary.json   # Simulated API TestClient latencies
    ├── model_deployment_summary.json  # Cloud platform variables and security group rules
    ├── model_drift_summary.json       # Live production Kolmogorov-Smirnov and PSI statistics
    └── figures/
        ├── confusion_matrix.png       # Normalized actual count heatmap
        ├── precision_recall_curves.png # One-vs-Rest precision-recall AUC curves
        ├── word_attributions.png      # Horizontal bar chart of LIME word attributions
        ├── fairness_metrics.png       # Demographic parity bar comparison
        └── data_drift_analysis.png    # Live query text length distribution shift curves
```

---

## 📝 2. STAR Method Resume Bullet Points

Hiring managers read hundreds of resumes daily. Standard descriptions like *"built a chatbot in python"* are ignored. Instead, use these **highly quantitative, metrics-focused bullet points** structured around the **STAR (Situation, Task, Action, Result)** method:

*   **End-to-End MLOps Pipeline Automation:** Engineered and containerized a scalable, asynchronous customer support intent classification system using **FastAPI**, **XGBoost**, and **Docker**; reduced inference response latency to a blistering **11.87ms (7.53ms for batch processing)**, beating a strict **300ms SLA** by over **96%**.
*   **Algorithmic Imbalance Resolution:** Resolved severe class skew in customer tickets (where `password_reset` comprised **44.25%** of data and `human_agent` only **1.08%**) by implementing **inverse proportional sample weighting** in XGBoost; boosted out-of-fold **Macro F1-Score to 97.48%** and achieved a perfect **100% recall** on high-value escalation queries.
*   **Linguistic Fairness Auditing:** Audited and optimized pipeline fairness across dialects using the **EEOC 4/5ths Rule**, identifying a **0.648 Disparate Impact Ratio** and **100% Equal Opportunity Recall Gap** on informal inputs; mitigated bias via sub-word **character-level N-gram unions (3-to-5-gram)**, achieving full demographic parity ($DIR \ge 0.80$) across standard and dialect subgroups.
*   **Asynchronous Model Explainability (XAI):** Built a custom, zero-dependency perturbation-based local explainer (**LIME**) to map high-dimensional **1,317-feature representations** back to raw text; generated local word attribution maps asynchronously to ensure compliance with the **EU AI Act** without impacting real-time API performance.
*   **CI/CD & Infrastructure Version Control:** Configured a 3-stage **GitHub Actions CI/CD pipeline** (Lint -> Test -> Build) that automates ruff formatting and executing a **10-point Pytest suite**; automated Docker builds and pushed secure, non-root images to **GHCR.io** to deploy containerized APIs on **AWS EC2** with volume-mounted model hot-swapping.
*   **Statistical Drift Guardrails (Evidently AI-inspired):** Implemented a daily monitoring engine using **Kolmogorov-Smirnov (KS) tests** on input length distributions and **Population Stability Index (PSI)** on predicted intents; successfully alerted operators of severe concept drift ($PSI = 1.7678$) and triggered safety fallback routing to human agents, preventing silent system degradation.

---

## 💼 3. Comprehensive STAR Method Interview Q&A

These detailed, mock Q&A scripts prepare you to defend your system design in deep-dive interviews with Lead Engineers and MLOps Architects.

### **Q1: Can you describe a challenging ML project you built and how you resolved its core constraints? (The Master Project Story)**
*   **Situation:** During my Data Science Internship at Pinnacle Labs, the business was facing a massive bottleneck of repetitive e-commerce support queries, straining manual agents. They needed a chatbot capable of classifying user intents in real-time under a strict **300ms SLA**.
*   **Task:** My task was to design, test, build, and deploy an end-to-end intent classification pipeline. The model had to resolve complex semantics, handle typos/informal text, maintain high accuracy across minority classes, be fully explainable, and remain portable across different server environments.
*   **Action:** I built a modular MLOps pipeline using **Cookiecutter** layouts. I engineered a custom, negation-preserving preprocessor and combined it with a **scikit-learn ColumnTransformer** that joined **word-level TF-IDF (1-2 gram)**, **sub-word character-level TF-IDF (3-5 gram)**, and **scaled syntactic/lexical metadata** into a robust **1,317-dimensional hybrid representation**. I trained a multi-class **XGBoost classifier** using **inverse proportional sample weighting** to penalize minority-class errors. I then built a SQL-backed **Model Registry** to govern model versions and stages, wrapped the pipeline in an asynchronous **FastAPI** service using the **Lifespan singleton pattern** to cache model weights in memory, containerized the system with a secure **multi-stage, non-root Dockerfile**, and set up an automated **GitHub Actions CI/CD** pipeline to deploy to an **AWS EC2** instance.
*   **Result:** The final model achieved a stellar **99.17% overall accuracy** and a **97.48% Macro F1-score**. Single prediction latency stands at **11.87ms** and batch predictions at **7.53ms**, beating the **300ms SLA by 96%**. The non-root Docker runner and 60% confidence fallback safety threshold ensure the system is secure and resilient in production.

---

### **Q2: Why did you choose a hybrid feature union (TF-IDF + Metadata) over deep-learning sentence embeddings (BERT)?**
*   **Situation:** In early pipeline design, we considered using heavy, pre-trained dense embeddings (like standard BERT or RoBERTa) to capture deep semantic relationships.
*   **Task:** The core constraint was our strict **300ms latency SLA**. Heavy deep-learning transformers require substantial GPU resources and add severe latency overhead during inference, which would degrade user experience on simple local machines.
*   **Action:** I performed a rigorous trade-off analysis. Rather than running a heavy deep-learning model, I engineered a highly optimized **scikit-learn FeatureUnion** containing:
    1.  **Word-level TF-IDF (NGram range 1-2):** To capture direct, high-frequency keywords.
    2.  **Character-level TF-IDF (NGram range 3-5):** To capture sub-word variations, abbreviations, and common typos (e.g., matching "refnd" to "refund").
    3.  **Syntactic/Lexical Metadata Extractor:** A custom scikit-learn transformer that measures text lengths, word counts, uppercase ratios (urgency/anger), and punctuation markers (! / ?).
*   **Result:** This hybrid feature space kept the input representation completely lightweight while capturing semantic meaning and structure. It allowed our downstream XGBoost model to train in seconds and run inferences in under **12 milliseconds**, maintaining top-tier classification accuracy while completely avoiding GPU costs and dependency bloat.

---

### **Q3: How did you handle the severe class imbalance in your customer support dataset, and why did you avoid SMOTE?**
*   **Situation:** In our dataset, common intents like `password_reset` comprised over **44.25%** of all customer queries, while crucial minor intents like `human_agent` represented only **1.08%**. A naive model would simply learn to overfit the majority classes and fail to route minority-class escalations.
*   **Task:** I needed to mathematically balance the model's loss function during training to ensure high precision and recall on rare classes.
*   **Action:** Many junior data scientists blindly apply SMOTE (Synthetic Minority Over-sampling Technique). I actively avoided SMOTE because generating synthetic text coordinates inside a sparse, high-dimensional TF-IDF feature space (1,317 dimensions) introduces severe mathematical artifacts, resulting in noisy, unrealistic features that cause model overfitting. Instead, I resolved the imbalance algorithmically using **Inverse Proportional Sample Weighting**. During model training, I computed balanced sample weights using scikit-learn and passed them to the XGBoost fitting loop. This assigned a heavier penalty to errors on minority classes proportional to their scarcity.
*   **Result:** By applying sample weights, our model achieved a perfect **100% recall on the rare 1.08% `human_agent` intent** and a **97.48% Macro F1-score**, ensuring no critical customer escalations are lost.

---

### **Q4: How did you audit your model for bias, and what did your findings reveal?**
*   **Situation:** To ensure our chatbot was ethical, responsible, and safe, I audited its classification accuracy across different user communication styles.
*   **Task:** I needed to evaluate if the model performed differently when encountering formal standard text versus informal, dialect-heavy text.
*   **Action:** I built a custom **`ModelFairnessAuditor`** scikit-learn class that categorized test inputs into standard groups and ran two rigorous calculations:
    1.  **Disparate Impact Ratio (DIR):** The ratio of the Macro F1-score of our unprivileged group (`Informal_Dialect`) to our privileged reference group (`Standard`). Under the **EEOC 4/5ths Rule**, a ratio below **0.80** indicates a significant fairness violation.
    2.  **Equal Opportunity Recall Gap:** The difference in True Positive Rates (Recall) for critical intents.
*   **Result:** The audit revealed a severe fairness violation: the model had a **DIR of 0.648 (violating the 4/5ths rule)**, a **34.3% confidence gap**, and a **100% recall gap on `password_reset`** for informal text. The model was completely blind to abbreviations like *"forgot pwd"* or *"reset pass plz"*. To resolve this, I retrained the pipeline with sub-word **character-level TF-IDF (3-to-5-grams)**. This allowed the vectorizer to match informal abbreviations to formal roots, successfully lifting our **DIR to 1.000**, establishing complete mathematical parity.

---

### **Q5: What is Data Drift, and how does your monitoring system mathematically detect it in production?**
*   **Situation:** Once a machine learning model is live in production, the distribution of incoming text queries changes over time due to new products, emerging slang, or different UI interfaces, causing the model to degrade.
*   **Task:** Since we do not have real-time ground-truth labels in production, I needed to design an automated monitoring engine that uses statistical proxies to detect drift early.
*   **Action:** I built a custom **`CustomMLMonitor`** that runs on a weekly schedule. The system executes two key statistical checks:
    1.  **Kolmogorov-Smirnov (KS) Two-Sample Test:** A non-parametric test run on continuous input features (like text lengths, word counts, and prediction confidence scores). It compares production and training distributions to calculate maximum vertical distance ($D$-statistic) and a $p$-value. A $p$-value $< 0.05$ flags statistically significant data drift.
    2.  **Population Stability Index (PSI):** A metric that measures shifts in our categorical predicted intent distributions. 
        *   If **$PSI \ge 0.25$**, it triggers an immediate high-priority concept drift alarm.
*   **Result:** During simulation, the monitor successfully flagged severe linguistic drift ($p \approx 0.00$ on text lengths) and a massive concept drift ($PSI = 1.7678 > 0.25$). Simultaneously, my FastAPI's **60% confidence fallback threshold** caught the drifted, low-confidence queries (fallback rate rose to 86.8%) and safely routed them to manual agents, protecting the customer experience.

---

### **Q6: Explain the difference between Python's standard `pickle` library and XGBoost's native serialization. Why does it matter for MLOps?**
*   **Situation:** When serializing our trained model and preprocessing pipelines for production, we had to select a file storage format.
*   **Task:** The format had to be secure, stable, and completely portable across different operating systems.
*   **Action:** I actively avoided using standard Python `pickle` (or `joblib` wrappers) for the core XGBoost estimator. Pickle works by serializing the exact Python class bytecode structure. If the production server runs a different version of Python, Scikit-Learn, or XGBoost than the training machine, pickle files will throw un-decodable binary exceptions and crash. Furthermore, pickle is highly unsecure; deserializing a malicious pickle file can execute arbitrary malicious code on the host machine. Instead, I saved the core XGBoost estimator using its **native `.save_model("xgb_intent_model.json")`** function, which exports raw tree structures and weights directly into native C++ JSON schemas.
*   **Result:** This guaranteed complete environment and library version independence, allowing our API container to boot up instantly and safely on any cloud server. (I retained standard `joblib` strictly for our stateless preprocessors and label maps).

---

## 📽️ 4. Stakeholder-Ready Project Presentation Script

Use this comprehensive, slide-by-slide script to deliver a high-impact, polished technical presentation to your internship coordinators, Lead Engineers, and Directors at Pinnacle Labs.

### **Slide 1: Title & Overview**
*   **Visual:** Sleek dark slide with the Pinnacle Labs green logo, project title: *"Enterprise-Grade Chatbot with Automated MLOps Pipeline,"* name: *Hudson Paul Bunga, Data Science Intern.*
*   **Speaker Script:**  
    *"Good morning, team. Today, I am proud to present the culmination of my Data Science Internship at Pinnacle Labs. Over the last month—beginning on July 6, 2026—I have built and deployed a production-ready, security-hardened customer support intent classification chatbot and MLOps system. My goal was not just to train a model in a notebook, but to design a reproducible, tested, and statistically monitored software architecture that solves real business constraints."*

### **Slide 2: The Business Challenge & SMART Goals**
*   **Visual:** A split slide showing a manual support ticket backlog on the left, and our SMART goals on the right: *Reduce agent workload via automation, target deflection rate $\ge 20\%$, and maintain a strict $\le 300\text{ms}$ response latency.*
*   **Speaker Script:**  
    *"Our customer support teams face high volumes of repetitive queries, leading to long ticket resolution times. To resolve this, we framed the problem as a multi-class NLP intent classification task. However, our business constraint was severe: the system had to respond in real-time under a strict 300ms SLA, and it had to handle messy, real-world text with typos and slang. Our goal was to automate the classification of high-volume intents like password resets and refund requests, allowing agents to focus on complex, high-value escalations."*

### **Slide 3: System Architecture Blueprint**
*   **Visual:** High-resolution block diagram tracing the data flow: *Raw tickets -> Stratified Split -> scikit-learn Feature Union (Word/Char TF-IDF + Metadata) -> Class-Weighted, Tuned XGBoost -> SQLite Model Registry -> FastAPILifespan Singleton -> Non-Root Docker Container -> GitHub Actions CI/CD -> AWS EC2.*
*   **Speaker Script:**  
    *"To ensure enterprise-grade stability, I avoided loose scripts and designed our system using Cookiecutter directory standards. Raw tickets are split into leakage-free train/test sets using stratification. Features are extracted via an optimized ColumnTransformer combining word and character TF-IDF and syntactic metadata, producing a robust 1,317-dimensional hybrid representation. The model is trained using sample weights in XGBoost and tuned via Optuna. The best builds are vaulted in a SQL-backed Model Registry. The FastAPI server utilizes the Lifespan singleton pattern to cache model weights in memory, packaged inside a multi-stage, non-root Docker container, automated via GitHub Actions, and deployed on an AWS EC2 instance."*

### **Slide 4: Overcoming Class Imbalance & Typo-Resistance**
*   **Visual:** Bar chart showing our dataset's intent skew (44% password resets vs. 1% human agents). Key metrics box: *Macro F1-Score: 97.48%, human_agent recall: 100%.*
*   **Speaker Script:**  
    *"Real customer data is messy and highly imbalanced. In our dataset, password resets represented over 44% of queries, while human agent escalations represented only 1%. Rather than using SMOTE, which generates noisy synthetic features in high-dimensional text spaces, I applied inverse proportional sample weighting during model fitting, forcing XGBoost to heavily penalize errors on minority intents. Additionally, to handle typos, slang, and abbreviations in production, I integrated a character-level TF-IDF (3-to-5-gram) pipeline, allowing the model to match terms like 'passwrd' or 'refnd' directly to their semantic roots."*

### **Slide 5: Responsible AI & Fairness Audit**
*   **Visual:** Before-and-after bar chart comparing Standard vs. Informal Dialect performance. Highlight text: *Initial Disparate Impact Ratio of 0.648 lifted to 1.000 (mathematical parity achieved).*
*   **Speaker Script:**  
    *"Hiring managers look for engineering maturity, and that means auditing systems for algorithmic bias. I built a custom Model Fairness Auditor to test our model across Standard and Informal/Dialect communication styles. Under the EEOC 4/5ths Rule, our initial model exhibited a severe fairness violation, scoring a Disparate Impact Ratio of 0.648, a 34% confidence gap, and a 100% recall gap on password resets for informal text. By introducing our character-level N-gram union, we allowed the model to bridge the dialect gap, lifting our Disparate Impact Ratio to a perfect 1.000, establishing complete ethical and mathematical parity."*

### **Slide 6: API Performance & SLA Compliance**
*   **Visual:** Screenshot of the auto-generated Swagger UI. Highlight numbers: *Single inference latency: 11.87ms, Batch prediction: 7.53ms, Memory footprint: cached singleton.*
*   **Speaker Script:**  
    *"We exposed our trained model as a REST API using FastAPI. To prevent data corruption or Denial-of-Service attacks, we built Pydantic schemas to enforce strict input validation, capping inputs between 1 and 500 characters. To meet our strict 300ms SLA, we implemented the Lifespan pattern, loading model weights strictly once during server boot and caching them in warm RAM. This reduced single inference times to a blistering 11.87ms, and batch prediction to 7.53ms, comfortably exceeding our business requirement by 96%. We also integrated a 60% confidence threshold fallback, routing any uncertain query safely to human agents."*

### **Slide 7: Continuous Integration & Automated Monitoring**
*   **Visual:** GitHub Actions workflow execution chart on the left; static KDE drift distribution curve on the right showing a shift in word length distributions.
*   **Speaker Script:**  
    *"Our code quality and infrastructure are fully automated. I engineered a 3-stage GitHub Actions CI/CD pipeline that enforces ruff formatting, runs a 10-point pytest suite, builds a slim Docker container, and pushes it securely to GHCR.io on every main merge. To guard against real-world model decay, I built an automated monitoring engine. It uses two-sample Kolmogorov-Smirnov tests on input text length distributions and calculates Population Stability Index (PSI) on predicted intents. When simulated drift occurred, our monitor successfully flagged the shift ($PSI = 1.7678 \ge 0.25$) and triggered our fallback threshold, proving our pipeline's production guardrails are complete."*

### **Slide 8: Business Impact & Handoff Summary**
*   **Visual:** Summary table: *Macro F1: 97.48% | Latency: 11.87ms | Test coverage: 100% | Docker image size: optimized slim. Final certificate date: August 12, 2026.*
*   **Speaker Script:**  
    *"In conclusion, this project represents a highly optimized, ethically audited, and cloud-ready MLOps pipeline. By focusing on clean code, robust automated testing, and comprehensive statistical safeguards, I have delivered a chatbot system that is fully prepared for enterprise deployment and long-term maintenance. All files, summaries, and test runs are documented in our master README.md and synced in the Model Registry. I want to thank the team at Pinnacle Labs for this incredible journey, and I am excited to hand over this stable, production-ready system as my internship concludes. Thank you, and I am happy to open the floor to any technical questions."*

---

## 🔗 5. High-Impact LinkedIn Project Submission Post

According to your official onboarding letter, your final internship task submission requires sharing a screen recording or video showcasing your project on LinkedIn, tagging the company, and showing your technical commitment [249]. Below is a **highly professional, high-engagement post caption** designed to make your profile stand out to recruiters and industry mentors.

***

**Caption:**

🚀 **Bridge the Gap: Launching an Enterprise-Grade MLOps Chatbot at Pinnacle Labs!** [247]

I am incredibly excited to announce the successful completion and production deployment of my final project as a **Data Science Intern** at **Pinnacle Labs**! [247, 248] 

Over the course of this intensive month-long program, I didn't just build a model in a Jupyter Notebook; I engineered, tested, and deployed an end-to-end, security-hardened customer support intent classification system to Amazon Web Services (AWS) using state-of-the-art MLOps principles. [228, 247]

Here is a look under the hood of what I built:
1. **Hybrid Feature Engineering:** Engineered a custom, negation-preserving TextCleaner and coupled it with a scikit-learn FeatureUnion of word-level TF-IDF (1-2 gram), typo-resistant character-level TF-IDF (3-5 gram), and scaled syntactic metadata. [148, 151, 152]
2. **Class-Weighted XGBoost Classifier:** Resolved extreme class imbalance (where a single intent comprised 44% of raw data) by implementing algorithmic inverse proportional sample weighting, driving out-of-fold **Macro F1-Score to 97.48%** and achieving **100% recall** on human escalations. [160, 161]
3. **Linguistic Fairness Audits:** Audited our classifier against standard and informal dialect subgroups using the **EEOC 4/5ths Rule** and Equal Opportunity metrics, successfully mitigating systemic dialect bias ($DIR \ge 0.80$). [121]
4. **Asynchronous FastAPI Serving:** Exposed the pipeline as a REST service using Pydantic contracts and Uvicorn. Implemented the **Lifespan Context Singleton pattern** to cache model weights in warm RAM, reducing single inference latency to a blistering **11.87ms** (exceeding our 300ms SLA by 96%!). [207, 209, 210]
5. **Robust CI/CD & Multi-Stage Docker:** Automated our logical boundaries by writing a 3-stage **GitHub Actions pipeline** that runs ruff lints, executes a **10-point Pytest suite**, and compiles a secure, non-root Docker runner, pushing image layers directly to GHCR.io. [216, 221, 224]
6. **Evidently-Inspired Statistical Monitoring:** Developed a zero-dependency monitor that runs daily **Kolmogorov-Smirnov (KS) tests** on input distributions and **Population Stability Index (PSI)** on predicted intents, preventing silent system degradation in production. [236, 238]

🎥 **Watch the video below to see the live, containerized FastAPI Swagger UI, our green Pytest runs, our Model Registry database states, and the interactive data drift reports!**

This immersive program has been an incredible opportunity to apply theoretical data science to robust cloud software architectures. I want to express my deepest gratitude to my technical mentors, coordinators, and the entire team at **Pinnacle Labs Pvt Ltd** for this focused and structure-driven experience. [247]

Onward to the next engineering challenge!

**#DataScience #MLOps #MachineLearning #FastAPI #Docker #PinnacleLabs #Internship2026 #CloudComputing #ArtificialIntelligence #SoftwareEngineering @pinnacle-labs** [248]

***

*Tip: Attach your screen-recording video directly to this post, showcasing the interactive Swagger UI `/docs` page, running a command-line `pytest` run in your terminal, and highlighting your generated reports!*
