import logging
from pathlib import Path
from src.models.evaluate_model import run_evaluation_pipeline

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def main():
    logger.info("Executing Phase 8 Model Evaluation Runner...")
    evaluation_summary = run_evaluation_pipeline()
    
    print("\nPhase 8 Evaluation Finished successfully!")
    print(f"Overall Accuracy: {evaluation_summary['metrics']['accuracy']:.2%}")
    print(f"Macro F1-Score: {evaluation_summary['metrics']['macro_f1']:.4f}")
    print(f"Macro ROC-AUC: {evaluation_summary['auc_metrics']['macro_roc_auc']:.4f}")
    print(f"Optimal Deflection Operating Threshold: {evaluation_summary['threshold_tuning']['best_operating_threshold']}")
    
if __name__ == "__main__":
    main()
