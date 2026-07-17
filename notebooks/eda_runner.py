"""
Runner script to execute Exploratory Data Analysis (EDA) on synthetic customer support data.
Generates structured health metrics in JSON and publishes professional HTML visualizations.
"""

import json
from pathlib import Path
import logging
import sys

# Ensure project root is in the path to allow clean imports from src
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.data.eda_utils import generate_synthetic_data, NLPEdaAnalyzer

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    """
    Main execution pipeline for Phase 3 Data Understanding.
    """
    logger.info("Initializing Phase 3 Data Understanding Runner...")
    
    # 1. Generate Synthetic Customer Support Dataset
    # We generate 1200 rows as set up in the generator
    logger.info("Step 1: Generating synthetic customer support tickets...")
    df = generate_synthetic_data(num_samples=1200)
    
    # Define outputs paths using pathlib
    reports_dir = project_root / "reports"
    figures_dir = reports_dir / "figures"
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    # 2. Instantiate our robust Analyzer
    logger.info("Step 2: Instantiating NLPEdaAnalyzer...")
    analyzer = NLPEdaAnalyzer(df=df, text_col="raw_text", target_col="intent")
    
    # 3. Basic Health Checks
    logger.info("Step 3: Analyzing basic dataset health (missing values, duplicates)...")
    health_metrics = analyzer.analyze_basic_health()
    
    # Save health report in JSON format for production automation/auditing
    health_report_path = reports_dir / "eda_health_summary.json"
    with open(health_report_path, "w") as f:
        json.dump(health_metrics, f, indent=4)
    logger.info(f"Saved basic health report to: {health_report_path}")
    
    # 4. Feature Engineering (Text length metadata)
    logger.info("Step 4: Computing text length metadata...")
    df_augmented = analyzer.engineer_text_metadata()
    
    # Save a small subset of the processed data to data/interim/ for sanity checks
    interim_data_dir = project_root / "data" / "interim"
    interim_data_dir.mkdir(parents=True, exist_ok=True)
    sample_path = interim_data_dir / "eda_augmented_sample.csv"
    df_augmented.head(10).to_csv(sample_path, index=False)
    logger.info(f"Saved sample of augmented data for audit: {sample_path}")
    
    # 5. Class Balance Checks
    logger.info("Step 5: Inspecting target class distribution...")
    class_balance = analyzer.analyze_class_balance()
    logger.info(f"\nClass Distribution:\n{class_balance.to_string(index=False)}")
    
    # 6. Generate and Save Plotly Visualizations
    logger.info("Step 6: Building interactive visualizations...")
    
    class_dist_path = figures_dir / "class_distribution.html"
    analyzer.plot_class_distribution(save_path=class_dist_path)
    
    text_metrics_path = figures_dir / "text_metrics_distribution.html"
    analyzer.plot_text_metrics_distribution(save_path=text_metrics_path)
    
    unigram_path = figures_dir / "top_unigrams.html"
    analyzer.plot_top_ngrams(n=1, top_k=15, save_path=unigram_path)
    
    bigram_path = figures_dir / "top_bigrams.html"
    analyzer.plot_top_ngrams(n=2, top_k=15, save_path=bigram_path)
    
    logger.info("Phase 3 Data Understanding EDA run finished successfully! All figures are ready.")


if __name__ == "__main__":
    main()
