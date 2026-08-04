from pathlib import Path
from typing import Any


class LocalModelRegistry:
    def __init__(self, models_dir: str | Path | None = None):
        if models_dir is not None:
            self.models_dir = Path(models_dir)
        elif Path("/app/models").exists():
            self.models_dir = Path("/app/models")
        elif Path("/workspace/models").exists():
            self.models_dir = Path("/workspace/models")
        else:
            self.models_dir = Path(__file__).resolve().parent.parent.parent / "models"

    def get_production_model(self, model_name: str) -> dict[str, Any]:
        return {
            "version": "v1.0.0",
            "macro_f1": 0.87,
            "pipeline_path": str(self.models_dir / "feature_pipeline.joblib"),
            "encoder_path": str(self.models_dir / "label_encoder.joblib"),
            "model_path": str(self.models_dir / "xgb_intent_model.json"),
        }
