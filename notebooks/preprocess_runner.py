import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure root workspace is in the python path
sys.path.append(str(Path.cwd()))

from src.features.preprocess import build_and_save_pipeline, split_and_stratify

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def generate_synthetic_raw_dataset(output_path: Path):
    """Generates a raw synthetic customer support tickets dataset and saves it to data/raw/."""
    logger.info("Generating mock raw dataset for Phase 4 run...")
    np.random.seed(42)
    
    intents = {
        "password_reset": [
            "I forgot my password, how can I reset it?",
            "Need to reset my password immediately.",
            "Can you help me unlock my account? Password reset link is not working.",
            "I want to change my account password.",
            "forgot password",
            "reset pass",
            "how to recover my password"
        ],
        "refund_request": [
            "I want a refund for my subscription.",
            "Can I get my money back?",
            "I was double charged, please refund me.",
            "reimbursement for item not received",
            "request refund",
            "cancel order and refund"
        ],
        "payment_issue": [
            "My credit card was declined during checkout.",
            "Payment failed but money was deducted.",
            "Cannot complete payment on the portal.",
            "billing transaction error",
            "card processing failed"
        ],
        "delivery_status": [
            "Where is my order? It is delayed.",
            "Track package number 18392",
            "I did not receive my parcel yet.",
            "shipping update please",
            "delivery delay status"
        ],
        "account_closure": [
            "I want to delete my account.",
            "Close my account and erase my data.",
            "How do I cancel my subscription permanently?",
            "terminate account"
        ],
        "product_query": [
            "Does this product come with a warranty?",
            "Is this item compatible with Mac OS?",
            "What sizes are available for this jacket?",
            "product specification check"
        ],
        "human_agent": [
            "Connect me to a real person.",
            "I want to speak with an agent.",
            "Human please, chatbot is not helping.",
            "talk to support agent"
        ]
    }
    
    records = []
    # Generate 1200 samples with class imbalance
    distribution = {
        "password_reset": 530,
        "refund_request": 245,
        "payment_issue": 170,
        "delivery_status": 150,
        "account_closure": 50,
        "product_query": 40,
        "human_agent": 15
    }
    
    for intent, count in distribution.items():
        phrases = intents[intent]
        for _ in range(count):
            phrase = np.random.choice(phrases)
            # Add occasional noise, random casing, extra spacing
            if np.random.rand() > 0.8:
                phrase = phrase.upper()
            if np.random.rand() > 0.8:
                phrase = "   " + phrase + "   "
            records.append({"text": phrase, "intent": intent})
            
    # Add a few blank/whitespace records to test robustness
    for _ in range(10):
        records.append({"text": "   ", "intent": "password_reset"})
        
    df = pd.DataFrame(records)
    # Shuffle dataset
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Raw dataset successfully saved to: {output_path}")


def main():
    logger.info("Initializing Phase 4 Data Preprocessing Pipeline Runner...")
    
    raw_data_path = Path("/workspace/data/raw/tickets.csv")
    processed_dir = Path("/workspace/data/processed")
    model_dir = Path("/workspace/models")
    
    # Generate raw data if not exists
    if not raw_data_path.exists():
        generate_synthetic_raw_dataset(raw_data_path)
        
    # 1. Load raw data
    df = pd.read_csv(raw_data_path)
    
    # 2. Split dataset strictly first with stratification to avoid leakage
    train_df, test_df = split_and_stratify(
        df=df,
        text_col="text",
        target_col="intent",
        test_size=0.2,
        random_state=42
    )
    
    # 3. Fit pipeline on training set, transform test set, and serialize artifacts
    _pipeline, metadata = build_and_save_pipeline(
        train_df=train_df,
        test_df=test_df,
        text_col="text",
        target_col="intent",
        output_dir=processed_dir,
        model_dir=model_dir
    )
    
    # Log run results and export metadata json
    logger.info(f"Phase 4 preprocessing completed successfully! Summary: {metadata}")
    
    import json
    metadata_path = Path("/workspace/reports/preprocessing_summary.json")
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)
    logger.info(f"Preprocessing metadata saved to: {metadata_path}")


if __name__ == "__main__":
    main()
