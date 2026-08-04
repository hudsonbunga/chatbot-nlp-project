import sys
from pathlib import Path

import pandas as pd

# Add root folder to sys.path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.models.tune_model import generate_synthetic_data, run_hyperparameter_tuning


def main():
    print("Executing Phase 7 Hyperparameter Tuning Runner...")

    # 1. Fetch raw data (simulating a CSV loading step)
    raw_data_path = Path("/workspace/data/raw/tickets.csv")
    if raw_data_path.exists():
        print(f"Loading raw tickets from: {raw_data_path}")
        df = pd.read_csv(raw_data_path)
    else:
        print(
            "Raw tickets file not found. Generating realistic synthetic customer queries..."
        )
        df = generate_synthetic_data(num_samples=1200)
        raw_data_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(raw_data_path, index=False)
        print(f"Raw data cached to: {raw_data_path}")

    # 2. Run hyperparameter tuning
    best_params, summary = run_hyperparameter_tuning(df)

    print("\nPhase 7 Hyperparameter Tuning complete!")
    print(f"Optimal learning_rate: {best_params.get('learning_rate')}")
    print(f"Optimal max_depth: {best_params.get('max_depth')}")
    print(f"Optimal n_estimators: {best_params.get('n_estimators')}")
    print(
        f"Best Stratified Cross-Validation F1-Macro: {summary.get('best_cv_macro_f1'):.4%}"
    )
    print("All outputs saved under configs/ and reports/.")


if __name__ == "__main__":
    main()
