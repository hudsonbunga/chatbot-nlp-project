import json
import logging

# Ensure workspace root is in PYTHONPATH
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.append("/workspace")

from src.models.monitor import CustomMLMonitor
from src.models.register_model import LocalModelRegistry

logger = logging.getLogger("monitoring_runner")
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def simulate_production_drift_batch(
    num_samples: int = 500, random_state: int = 42
) -> pd.DataFrame:
    """
    Simulates a messy live production dataset with substantial linguistic,
    categorical, and confidence data drift.
    """
    np.random.seed(random_state)

    # 1. We simulate extreme linguistic drift: much shorter, informal queries with abbreviations and typos
    drift_templates = {
        "password_reset": [
            "pw reset",
            "reset pwd",
            "need pass link",
            "cant login pwd",
            "login fail pass link",
        ],
        "refund_request": [
            "refund",
            "refund money",
            "want cash back",
            "double billing refund",
            "order refund please",
        ],
        "payment_issue": [
            "card decline",
            "pay fail",
            "card error 404",
            "bill double charge",
            "how to pay card fail",
        ],
        "delivery_status": [
            "where pkg",
            "package tracking late",
            "pkg status tracking",
            "track order #982",
            "late delivery pkg",
        ],
    }

    # 2. We inject severe concept drift: 30% of incoming production traffic consists of complete Out-of-Domain (OOD) gibberish/spam
    ood_queries = [
        "apple banana juice fruit",
        "hello hi is anyone there",
        "nice weather today weather",
        "buy crypto coin cheap",
        "google gravity anti gravity falling apples",
        "test query system administrator test",
        "yes",
        "no",
        "thanks ok bye",
        "random string token text",
    ]

    classes = list(drift_templates.keys())
    # We heavily skew target intents to simulate a refund spike due to a delivery outage (Categorical Drift)
    proportions = [0.15, 0.50, 0.15, 0.20]

    data = []
    for _ in range(num_samples):
        # 30% chance to generate an Out-of-Domain spam query
        if np.random.rand() < 0.30:
            text = np.random.choice(ood_queries)
            data.append(
                {"text": text, "intent": "human_agent"}
            )  # Should evaluate with low confidence
        else:
            lbl = np.random.choice(classes, p=proportions)
            text = np.random.choice(drift_templates[lbl])
            # Add occasional uppercase shouting
            if np.random.rand() < 0.20:
                text = text.upper() + "!!!"
            data.append({"text": text, "intent": lbl})

    df_prod = pd.DataFrame(data)
    return df_prod


def main():
    logger.info("Starting Phase 18: Automated Model Drift Diagnostics Suite...")

    # Step 1: Load our Baseline training data
    baseline_path = Path("/workspace/data/raw/tickets.csv")
    if not baseline_path.exists():
        logger.error(
            "Baseline tickets.csv not found! Run rebuild_and_train script first."
        )
        sys.exit(1)
    df_baseline = pd.read_csv(baseline_path)

    # Step 2: Load our active Production model pipeline from Model Registry
    registry = LocalModelRegistry()
    prod_meta = registry.get_production_model("Customer_Support_Intent_Classifier")
    if not prod_meta:
        logger.error(
            "No active Production model registered! Run rebuild_and_train script first."
        )
        sys.exit(1)

    logger.info(f"Loaded Production model version: {prod_meta['version']}")

    pipeline = joblib.load(prod_meta["pipeline_path"])
    label_encoder = joblib.load(prod_meta["encoder_path"])
    model = xgb.XGBClassifier()
    model.load_model(prod_meta["model_path"])

    # Step 3: Extract Baseline confidence scores
    logger.info("Scoring baseline datasets to extract confidence reference curves...")
    X_base_feat = pipeline.transform(df_baseline)
    from scipy.sparse import issparse

    if issparse(X_base_feat):
        X_base_feat = X_base_feat.tocsr().astype(np.float32)
    base_probs = model.predict_proba(X_base_feat)
    baseline_confidences = np.max(base_probs, axis=1)

    # Step 4: Simulate Production Traffic Batch
    logger.info(
        "Simulating live production queries batch with injected statistical data and concept drift..."
    )
    df_production = simulate_production_drift_batch(num_samples=500, random_state=42)
    df_production.to_csv("/workspace/data/raw/production_tickets.csv", index=False)

    # Step 5: Score Production Queries through the active model pipeline
    X_prod_feat = pipeline.transform(df_production)
    if issparse(X_prod_feat):
        X_prod_feat = X_prod_feat.tocsr().astype(np.float32)

    prod_probs = model.predict_proba(X_prod_feat)
    production_predictions_enc = np.argmax(prod_probs, axis=1)
    production_predictions = label_encoder.classes_[production_predictions_enc]
    production_confidences = np.max(prod_probs, axis=1)

    # Step 6: Run Drift Monitoring Engine
    monitor = CustomMLMonitor(
        baseline_df=df_baseline, text_col="text", target_col="intent"
    )

    drift_report = monitor.analyze_drift(
        production_df=df_production,
        production_predictions=production_predictions,
        production_confidences=production_confidences,
        baseline_confidences=baseline_confidences,
    )

    # Add metadata to summary report
    drift_report["metadata"] = {
        "baseline_samples": len(df_baseline),
        "production_samples": len(df_production),
        "active_model_version": prod_meta["version"],
        "monitoring_checkpoint_timestamp": pd.Timestamp.now().isoformat() + "Z",
    }

    # Save Report
    report_path = Path("/workspace/reports/model_drift_summary.json")
    with open(report_path, "w") as f:
        json.dump(drift_report, f, indent=4)
    logger.info(f"Model monitoring drift report logged to: {report_path}")

    # Step 7: Generate static figures comparison
    fig_path = Path("/workspace/reports/figures/data_drift_analysis.png")
    monitor.generate_drift_visualization(
        production_df=df_production,
        production_confidences=production_confidences,
        baseline_confidences=baseline_confidences,
        save_path=fig_path,
    )

    # Output quick executive summary to terminal
    print("\n" + "=" * 50)
    print("      PINNACLE LABS - PRODUCTION DRIFT ALERTS")
    print("=" * 50)
    print(
        f"Retraining Recommended?    : {'⚠️ YES (Retraining recommended)' if drift_report['retraining_recommended'] else '✅ NO (Stable)'}"
    )
    print(
        f"Linguistic Scale KS Drift : {'Drift Detected' if drift_report['metrics']['char_count']['drift_detected'] else 'Stable'}"
    )
    print(
        f"Model Confidence KS Drift : {'Drift Detected' if drift_report['metrics']['model_confidence']['drift_detected'] else 'Stable'}"
    )
    print(
        f"Categorical Intent PSI    : {drift_report['concept_drift']['intent_stability_index_psi']:.4f} ({drift_report['concept_drift']['drift_level']})"
    )
    print(
        f"Fallback/Escalation Spike  : {drift_report['safeguards']['production_fallback_rate']:.2%} (Baseline: {drift_report['safeguards']['baseline_fallback_rate']:.2%})"
    )
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()
