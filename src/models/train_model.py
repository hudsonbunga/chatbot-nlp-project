import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

from src.features.build_features import TextMetadataExtractor
from src.features.preprocess import TextCleaner

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def generate_synthetic_data(
    num_samples: int = 1200, random_state: int = 42
) -> pd.DataFrame:
    """
    Generates a realistic synthetic customer support ticket dataset with severe class imbalance
    to match the intent distribution seen in our Exploratory Data Analysis.
    """
    np.random.seed(random_state)

    # Class proportions to replicate Phase 3 distributions
    classes = [
        "password_reset",
        "refund_request",
        "payment_issue",
        "delivery_status",
        "account_closure",
        "product_query",
        "human_agent",
    ]
    proportions = [0.44, 0.20, 0.14, 0.13, 0.04, 0.03, 0.02]

    # Text templates for each class
    templates = {
        "password_reset": [
            "I forgot my password, how do I reset it?",
            "Can you help me reset my password?",
            "Need a password reset link. HELP!",
            "I'm locked out of my account. Reset my password.",
            "Where is the password reset page? My login is failing.",
            "Can't remember my login password, please send reset link.",
        ],
        "refund_request": [
            "I want a refund for my order.",
            "Where is my money? Requesting order refund.",
            "The product arrived damaged, I need a refund immediately.",
            "How do I request a refund for this double charge?",
            "Please process a refund back to my card.",
            "I cancelled my reservation, where is my refund?",
        ],
        "payment_issue": [
            "My payment failed but money was deducted.",
            "Why was my card declined during checkout?",
            "Getting credit card transaction error code 404.",
            "I got double billed for my subscription today.",
            "Payment is not working, can you help me pay?",
            "Is there another payment option? My bank card is blocked.",
        ],
        "delivery_status": [
            "Where is my package? It is late.",
            "Can I track my delivery status online?",
            "My order was marked delivered but I didn't get it.",
            "Can you check the shipping status of order #98213?",
            "When will my delivery arrive? It is delayed by 3 days.",
            "Track my package and give me delivery updates.",
        ],
        "account_closure": [
            "I want to delete my account permanently.",
            "How do I close my profile on your website?",
            "Please deactivate my account and delete my data.",
            "Close my account immediately. No longer interested.",
            "Requesting permanent account termination.",
        ],
        "product_query": [
            "Is this item compatible with my laptop?",
            "Do you have this shoes in size 10 blue color?",
            "What is the warranty period for this device?",
            "Can I get a user manual for this product?",
            "Are there discount coupons available for bulk purchases?",
        ],
        "human_agent": [
            "Transfer me to a human representative.",
            "I want to speak with a real person, not a bot.",
            "Agent please.",
            "Can I talk to a live customer care agent?",
            "This chat is unhelpful, connect me to support staff.",
        ],
    }

    # Generate labels based on proportions
    labels = np.random.choice(classes, size=num_samples, p=proportions)

    data = []
    for label in labels:
        # Get random template and optionally inject typos/noise/caps
        text = np.random.choice(templates[label])

        # Inject capitalization noise to simulate angry/frustrated users
        if np.random.rand() < 0.15:
            text = text.upper()
        # Inject standard punctuation variations
        if np.random.rand() < 0.20:
            text += "!!!" if np.random.rand() < 0.5 else "???"

        data.append({"text": text, "intent": label})

    df = pd.DataFrame(data)

    # Inject a few empty inputs to match EDA finding of raw whitespace/nulls
    empty_indices = np.random.choice(
        num_samples, size=int(num_samples * 0.01), replace=False
    )
    for idx in empty_indices:
        df.at[idx, "text"] = "   " if np.random.rand() < 0.5 else ""

    return df


def train_intent_classifier(
    df: pd.DataFrame,
    text_col: str = "text",
    target_col: str = "intent",
    models_dir: Path | None = None,
    reports_dir: Path | None = None,
) -> tuple[xgb.XGBClassifier, dict[str, Any]]:
    """
    Trains a production-grade, class-balanced XGBoost intent classifier using dense hybrid feature pipelines.
    """
    logger.info("Initializing Phase 6: Model Development...")

    root_dir = Path(__file__).resolve().parent.parent.parent
    if models_dir is None:
        if Path("/app/models").exists():
            models_dir = Path("/app/models")
        elif Path("/workspace/models").exists():
            models_dir = Path("/workspace/models")
        else:
            models_dir = root_dir / "models"
    if reports_dir is None:
        if Path("/app/reports").exists():
            reports_dir = Path("/app/reports")
        elif Path("/workspace/reports").exists():
            reports_dir = Path("/workspace/reports")
        else:
            reports_dir = root_dir / "reports"

    # Ensure outputs exist
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Split train and test
    logger.info("Step 1: Splitting dataset into training and testing partitions...")
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df[target_col]
    )
    logger.info(
        f"Split complete. Train count: {len(train_df)}, Test count: {len(test_df)}"
    )

    # Step 2: Encode target labels
    logger.info("Step 2: Encoding text target intents to numeric values...")
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train_df[target_col])
    y_test = label_encoder.transform(test_df[target_col])

    # Save the label encoder
    label_encoder_path = models_dir / "label_encoder.joblib"
    joblib.dump(label_encoder, label_encoder_path)
    logger.info(f"Label encoder serialized to {label_encoder_path}")

    # Step 3: Compile Feature Engineering Pipeline
    logger.info(
        "Step 3: Compiling Hybrid Feature Pipelines (TF-IDF + Syntactic metadata)..."
    )

    word_vectorizer = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
    char_vectorizer = TfidfVectorizer(
        analyzer="char", max_features=1000, ngram_range=(3, 5)
    )
    metadata_extractor = TextMetadataExtractor(text_col=text_col)

    # Build text feature pipelines
    word_pipe = Pipeline(
        [("cleaner", TextCleaner(text_col=text_col)), ("word_tfidf", word_vectorizer)]
    )

    char_pipe = Pipeline(
        [("cleaner", TextCleaner(text_col=text_col)), ("char_tfidf", char_vectorizer)]
    )

    # Union of TF-IDF vectors
    tfidf_union = FeatureUnion([("word", word_pipe), ("char", char_pipe)])

    # Combine TF-IDF features and syntactic metadata scaling
    feature_pipeline = ColumnTransformer(
        transformers=[
            ("text_features", tfidf_union, text_col),
            ("meta_features", metadata_extractor, text_col),
        ]
    )

    # Step 4: Transform Train and Test features
    logger.info("Step 4: Transforming text features...")
    X_train_transformed = feature_pipeline.fit_transform(train_df)
    X_test_transformed = feature_pipeline.transform(test_df)

    # Since FeatureUnion/ColumnTransformer returns scipy sparse matrix for text TF-IDF,
    # and XGBoost is efficient with it, we convert to CSR sparse if not already, or dense for metadata
    # We convert to float32 dense or sparse csr
    from scipy.sparse import issparse

    if issparse(X_train_transformed):
        X_train_transformed = X_train_transformed.tocsr().astype(np.float32)
        X_test_transformed = X_test_transformed.tocsr().astype(np.float32)

    # Save feature pipeline
    feature_pipeline_path = models_dir / "feature_pipeline.joblib"
    joblib.dump(feature_pipeline, feature_pipeline_path)
    logger.info(f"Feature engineering pipeline serialized to {feature_pipeline_path}")

    # Step 5: Address Class Imbalance with Sample Weights
    logger.info("Step 5: Calculating balanced sample weights for XGBoost...")
    # Compute inverse proportional weights to heavily penalize minority errors
    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)

    # Step 6: Initialize and train XGBoost
    logger.info("Step 6: Training class-weighted XGBoost Intent Classifier...")
    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=len(label_encoder.classes_),
        max_depth=4,
        learning_rate=0.1,
        n_estimators=150,
        random_state=42,
        eval_metric="mlogloss",
        use_label_encoder=False,
    )

    start_time = time.time()
    model.fit(X_train_transformed, y_train, sample_weight=sample_weights)
    training_duration = time.time() - start_time
    logger.info(f"Training finished in {training_duration:.4f} seconds.")

    # Step 7: Serialize XGBoost model natively
    model_path = models_dir / "xgb_intent_model.json"
    model.save_model(str(model_path))
    logger.info(f"XGBoost model natively serialized in JSON to {model_path}")

    # Step 8: Evaluate performance on test data
    logger.info("Step 8: Evaluating classifier on unseen test split...")
    preds = model.predict(X_test_transformed)

    accuracy = accuracy_score(y_test, preds)
    macro_f1 = f1_score(y_test, preds, average="macro")
    weighted_f1 = f1_score(y_test, preds, average="weighted")

    report = classification_report(
        y_test, preds, target_names=label_encoder.classes_, output_dict=True
    )

    logger.info(f"Baseline accuracy: {accuracy:.4%}")
    logger.info(f"Macro F1-Score: {macro_f1:.4f}")

    # Step 9: Save run metrics to file
    summary_report = {
        "train_samples": len(train_df),
        "test_samples": len(test_df),
        "training_duration_seconds": training_duration,
        "classes": list(label_encoder.classes_),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "classification_report": report,
        "model_serialization_path": str(model_path),
    }

    import json

    report_path = reports_dir / "model_training_summary.json"
    with open(report_path, "w") as f:
        json.dump(summary_report, f, indent=4)
    logger.info(f"Model evaluation report saved to {report_path}")

    return model, summary_report


if __name__ == "__main__":
    df = generate_synthetic_data(num_samples=1200, random_state=42)
    root_dir = Path(__file__).resolve().parent.parent.parent
    raw_dir = root_dir / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(raw_dir / "tickets.csv", index=False)
    train_intent_classifier(df)
