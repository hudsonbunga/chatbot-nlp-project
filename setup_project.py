import os
from pathlib import Path
import logging

# Configure logging to output progress clearly
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# Define the exact folder structure based on Phase 2 industry blueprints
FOLDERS = [
    "data/raw",
    "data/interim",
    "data/processed",
    "data/external",
    "notebooks",
    "src/data",
    "src/features",
    "src/models",
    "src/visualization",
    "models",
    "configs",
    "tests",
    "reports/figures",
    "reports/monitoring",
    "deployment/api",
    "deployment/docker",
    ".github/workflows"
]

def initialize_scaffolding():
    base_dir = Path.cwd()
    logging.info(f"Initializing project directory structure in: {base_dir}")
    
    for folder_path in FOLDERS:
        full_path = base_dir / folder_path
        # Create directories idempotently (exist_ok=True)
        full_path.mkdir(parents=True, exist_ok=True)
        logging.info(f"Directory verified: {folder_path}/")
        
        # Touch a .gitkeep file so Git tracks empty directories
        gitkeep_file = full_path / ".gitkeep"
        if not gitkeep_file.exists():
            gitkeep_file.touch()
            logging.info(f"  --> Touched .gitkeep in {folder_path}/")

if __name__ == "__main__":
    initialize_scaffolding()
    print("scaffolding_completed")
