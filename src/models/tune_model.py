import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

# Ensure workspace is in sys.path
sys.path.append(str(Path(__file__).resolve().parents[2]))

import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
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
    np.random.seed(random_state)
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

    labels = np.random.choice(classes, size=num_samples, p=proportions)
    data = []
    for label in labels:
        text = np.random.choice(templates[label])
        if np.random.rand() < 0.15:
            text = text.upper()
        if np.random.rand() < 0.20:
            text += "!!!" if np.random.rand() < 0.5 else "???"
        data.append({"text": text, "intent": label})

    return pd.DataFrame(data)


def run_hyperparameter_tuning(
    df: pd.DataFrame,
    text_col: str = "text",
    target_col: str = "intent",
    configs_dir: Path = Path("/workspace/configs"),
    reports_dir: Path = Path("/workspace/reports"),
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Executes RandomizedSearchCV tuning over our XGBoost Model parameters using
    hybrid TF-IDF and Syntactic metadata feature extraction pipelines.
    """
    logger.info("Initializing Phase 7: Hyperparameter Tuning...")
    configs_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Target Encoding
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(df[target_col])

    # Build the complete hybrid feature extraction pipeline
    word_vectorizer = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
    char_vectorizer = TfidfVectorizer(
        analyzer="char", max_features=1000, ngram_range=(3, 5)
    )
    metadata_extractor = TextMetadataExtractor(text_col=text_col)

    word_pipe = Pipeline(
        [("cleaner", TextCleaner(text_col=text_col)), ("word_tfidf", word_vectorizer)]
    )

    char_pipe = Pipeline(
        [("cleaner", TextCleaner(text_col=text_col)), ("char_tfidf", char_vectorizer)]
    )

    tfidf_union = FeatureUnion([("word", word_pipe), ("char", char_pipe)])

    feature_pipeline = ColumnTransformer(
        transformers=[
            ("text_features", tfidf_union, text_col),
            ("meta_features", metadata_extractor, text_col),
        ]
    )

    logger.info("Extracting high-dimensional features for CV training...")
    X_transformed = feature_pipeline.fit_transform(df)

    # Calculate balance sample weights on the target matrix
    logger.info("Computing balanced sample weights...")
    sample_weights = compute_sample_weight(class_weight="balanced", y=y_encoded)

    # XGBoost Base Estimator
    estimator = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=len(label_encoder.classes_),
        eval_metric="mlogloss",
        random_state=42,
    )

    # Define Parameter Grid Search Space (mimicking our Bayesian log sampling where possible)
    param_distributions = {
        "learning_rate": [0.01, 0.05, 0.1, 0.15, 0.2, 0.3],
        "max_depth": [3, 4, 5, 6, 7],
        "n_estimators": [50, 100, 150, 200, 250],
        "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
        "gamma": [0, 0.1, 0.2, 0.3, 0.4],
    }

    # Set up Cross Validation splits (Stratified to protect low-sample minority intents)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    logger.info("Initializing RandomizedSearchCV...")
    # Squeeze out highest Macro F1
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_distributions,
        n_iter=15,
        scoring="f1_macro",
        cv=cv,
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )

    start_time = time.time()
    # Scikit-Learn RandomizedSearchCV accepts fit_params.
    # XGBoost accepts sample_weight during fit.
    search.fit(X_transformed, y_encoded, sample_weight=sample_weights)
    tuning_duration = time.time() - start_time

    logger.info(f"Hyperparameter tuning completed in {tuning_duration:.2f} seconds.")

    best_params = search.best_params_
    best_score = search.best_score_

    logger.info(f"Optimal parameters found: {best_params}")
    logger.info(f"Best Stratified CV Macro F1: {best_score:.4f}")

    # Serialize optimal hyperparameters to configs directory
    yaml_path = configs_dir / "best_xgb_params.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(best_params, f, default_flow_style=False)
    logger.info(f"Tuned configuration serialized to: {yaml_path}")

    # Compile summary statistics
    summary_report = {
        "num_trials": 15,
        "cv_folds": 3,
        "tuning_duration_seconds": tuning_duration,
        "best_cv_macro_f1": float(best_score),
        "best_parameters": best_params,
        "parameter_grid_ranges": {
            k: [
                (
                    float(x)
                    if isinstance(x, (np.floating, float))
                    else int(x) if isinstance(x, (np.integer, int)) else x
                )
                for x in v
            ]
            for k, v in param_distributions.items()
        },
        "all_runs": [
            {
                "params": {
                    pk: (
                        float(pv)
                        if isinstance(pv, (np.floating, float))
                        else int(pv) if isinstance(pv, (np.integer, int)) else pv
                    )
                    for pk, pv in r_params.items()
                },
                "mean_macro_f1": float(r_score),
            }
            for r_score, r_params in zip(
                search.cv_results_["mean_test_score"], search.cv_results_["params"]
            )
        ],
    }

    json_path = reports_dir / "hyperparameter_tuning_summary.json"
    with open(json_path, "w") as f:
        json.dump(summary_report, f, indent=4)
    logger.info(f"Hyperparameter tuning report saved to: {json_path}")

    return best_params, summary_report


if __name__ == "__main__":
    df = generate_synthetic_data(num_samples=1200)
    run_hyperparameter_tuning(df)
