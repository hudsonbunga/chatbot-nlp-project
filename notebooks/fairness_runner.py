import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure workspace root is in sys.path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.models.fairness_audit import (
    ModelFairnessAuditor,
    plot_fairness_disparities_png,
)

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def generate_augmented_audit_dataset(num_samples: int = 400, random_state: int = 42) -> pd.DataFrame:
    """
    Generates a synthetic customer support dataset with augmented demographic styles
    (Standard/Formal vs. Informal/Dialect/Messy) to perform fairness auditing.
    """
    np.random.seed(random_state)
    
    classes = [
        "password_reset", "refund_request", "payment_issue", 
        "delivery_status", "account_closure", "product_query", "human_agent"
    ]
    proportions = [0.44, 0.20, 0.14, 0.13, 0.04, 0.03, 0.02]
    
    # Templates split by standard English and informal dialect/messy English styles
    templates = {
        "password_reset": {
            "Standard": [
                "I forgot my password, how do I reset it?",
                "Can you help me reset my password?",
                "Where is the password reset page? My login is failing.",
                "Can't remember my login password, please send reset link."
            ],
            "Informal_Dialect": [
                "forgot pwd help reset",
                "can u reset my pass plz??",
                "pwd reset link now",
                "lost pass cant get in account reset it"
            ]
        },
        "refund_request": {
            "Standard": [
                "I want a refund for my order.",
                "Where is my money? Requesting order refund.",
                "Please process a refund back to my card."
            ],
            "Informal_Dialect": [
                "need refund asap",
                "refund me now money back",
                "product broke want refund cash"
            ]
        },
        "payment_issue": {
            "Standard": [
                "My payment failed but money was deducted.",
                "Why was my card declined during checkout?",
                "Getting credit card transaction error code 404."
            ],
            "Informal_Dialect": [
                "payment fail money gone",
                "card declined help me buy",
                "why charge double card error"
            ]
        },
        "delivery_status": {
            "Standard": [
                "Where is my package? It is late.",
                "Can I track my delivery status online?",
                "My order was marked delivered but I didn't get it."
            ],
            "Informal_Dialect": [
                "where package late 3 days",
                "track my order number",
                "says delivered but not here"
            ]
        },
        "account_closure": {
            "Standard": [
                "I want to delete my account permanently.",
                "How do I close my profile on your website?"
            ],
            "Informal_Dialect": [
                "close account delete data",
                "wanna close my profile now"
            ]
        },
        "product_query": {
            "Standard": [
                "Is this item compatible with my laptop?",
                "Do you have this shoes in size 10 blue color?"
            ],
            "Informal_Dialect": [
                "does this work with pc",
                "size 10 blue available?"
            ]
        },
        "human_agent": {
            "Standard": [
                "Transfer me to a human representative.",
                "I want to speak with a real person, not a bot."
            ],
            "Informal_Dialect": [
                "gimme human agent",
                "connect to real person chat sucks"
            ]
        }
    }
    
    data = []
    labels = np.random.choice(classes, size=num_samples, p=proportions)
    styles = np.random.choice(["Standard", "Informal_Dialect"], size=num_samples, p=[0.60, 0.40])
    
    for label, style in zip(labels, styles):
        text = np.random.choice(templates[label][style])
        # Add random noise/shouting for informal dialect subgroup
        if style == "Informal_Dialect":
            if np.random.rand() < 0.3:
                text = text.upper()
            if np.random.rand() < 0.4:
                text += "!!!"
        data.append({
            "text": text,
            "intent": label,
            "sensitive_style": style
        })
        
    return pd.DataFrame(data)


def main():
    logger.info("Initializing Phase 10 Model Fairness Runner...")
    models_dir = Path("/workspace/models")
    reports_dir = Path("/workspace/reports")
    
    # Load model and pipelines
    from src.models.evaluate_model import load_model_and_pipeline
    feature_pipeline, label_encoder, model = load_model_and_pipeline(models_dir)
    
    # Generate augmented audit data
    df_audit = generate_augmented_audit_dataset(num_samples=400)
    
    # Instantiate fairness auditor
    auditor = ModelFairnessAuditor(
        feature_pipeline=feature_pipeline,
        label_encoder=label_encoder,
        model=model
    )
    
    # Run Fairness Audit
    audit_results = auditor.evaluate_fairness(
        df=df_audit,
        text_col="text",
        target_col="intent",
        sensitive_col="sensitive_style"
    )
    
    logger.info("Fairness metrics calculated.")
    logger.info(f"Privileged subgroup: {audit_results['privileged_group']}")
    
    # Output fairness summary report
    report_path = reports_dir / "fairness_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(audit_results, f, indent=4)
    logger.info(f"Fairness summary logged successfully to: {report_path}")
    
    # Plot metric distributions
    plot_fairness_disparities_png(
        audit_summary=audit_results,
        save_path=reports_dir / "figures/fairness_metrics.png"
    )
    
    logger.info("Phase 10 Fairness Evaluation Runner completed successfully!")


if __name__ == "__main__":
    main()
