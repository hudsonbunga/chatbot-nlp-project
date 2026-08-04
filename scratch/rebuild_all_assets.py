"""Script to rebuild all project data and model assets from scratch."""

import logging
import sys
from pathlib import Path

# Ensure root workspace is in the python path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.models.train_model import generate_synthetic_data, train_intent_classifier

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Rebuilds synthetic datasets, feature pipelines, encoders, and intent classifier models."""
    logger.info("Rebuilding all project assets (data, pipelines, models)...")

    raw_dir = root_dir / "data" / "raw"
    models_dir = root_dir / "models"
    reports_dir = root_dir / "reports"

    raw_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Generate synthetic raw dataset
    logger.info("Generating synthetic customer support tickets dataset...")
    df = generate_synthetic_data(num_samples=1200, random_state=42)
    tickets_path = raw_dir / "tickets.csv"
    df.to_csv(tickets_path, index=False)
    logger.info(f"Saved synthetic dataset to: {tickets_path}")

    # Train model and serialize pipeline, label encoder, and XGBoost model
    logger.info("Training intent classifier and serializing model artifacts...")
    train_intent_classifier(df, models_dir=models_dir, reports_dir=reports_dir)

    logger.info("All assets successfully rebuilt!")


if __name__ == "__main__":
    main()
